# Technical Specification: `kvrouter` — Prefix-Aware LLM Router & KV-Cache Autoscaler

**Target Stack:** Go 1.23+, Kubernetes (`kind` / EKS / GKE), vLLM & `llama.cpp` (`llama-server`), Prometheus + KEDA (or `client-go` controller)  
**Target Roles:** Inference Engineering / AI Infrastructure (vLLM / Inferact, Databricks, NVIDIA, Rescale)

---

## 1. Prior Art & Project Positioning

Standard L7 load balancers (Envoy round-robin, K8s `Service`, least-connections) are **KV-cache blind**: they scatter multi-turn conversations and shared system prompts across replicas, forcing redundant prefill compute and inflating Time-to-First-Token (TTFT) by 2–10× while wasting GPU HBM on duplicate KV blocks.

### Landscape Comparison

| System | Control / Data Plane | Routing Mechanism | KV State Tracking | Autoscaling / Scope |
| :--- | :--- | :--- | :--- | :--- |
| **llm-d + K8s GAIE (EPP)** | Envoy (`ext-proc`) + Go EPP + `InferencePool` CRD | Pluggable scorers (`prefix-cache`, `kv-cache-utilization`, `queue`) | Approximate prefix index + pod `/metrics` scrape | External HPA / custom scalers; full K8s SIG standard |
| **vLLM Production Stack** | Python/Go router + K8s Helm stack | Session/prefix-aware + round-robin | Local prefix cache map + LMCache integration | K8s HPA on vLLM Prometheus metrics |
| **SGLang Router** | Rust data-parallel router | Approximate Radix Tree + cache-aware load balancing | In-router radix tree synced with worker load | Built for SGLang RadixAttention clusters |
| **ByteDance AIBrix** | Go K8s control plane + Envoy gateway plugin | Prefix-cache + least-request + LoRA-aware | Distributed KV cache engine + pod metrics | Custom KPA/APA GPU autoscaler |
| **NVIDIA Dynamo** | Rust/Python distributed runtime + NIXL | KV-aware routing across disaggregated Prefill/Decode pools | Event-driven KV block publisher (`KVRouter`) | SLA-based planner scaling P & D pools independently |
| **`kvrouter` (This Project)** | **Single-binary Go reverse proxy + K8s autoscaler** | **Chunked prefix index + bounded-load consistent hashing + composite scorer** | **Router-local LRU/TTL prefix index + `/metrics` scraper + optimistic in-flight counter** | **Prometheus-driven KEDA `ScaledObject` (or lightweight Go controller) on queue + KV pressure** |

### Defensible Scope
This project intentionally **does not** reimplement Envoy `ext-proc`, disaggregated Prefill/Decode, or cross-node KV transfer (LMCache/NIXL). Instead, it delivers a **clean, self-contained, single-binary Go data plane + K8s autoscaling loop** that isolates the core inference-routing tradeoffs—cache locality vs. tail-latency hotspotting vs. stale telemetry—and proves them with reproducible, zero-cost local benchmarks and an optional $5 spot-GPU vLLM validation.

---

## 2. System Architecture

```mermaid
flowchart LR
    C["OpenAI Clients (SSE / JSON)"] --> P["HTTP/SSE Proxy (Go)"]
    P --> E["Prefix Extractor (256B rolling hashes)"]
    E --> R["Composite Router (LRU/TTL + Bounded-Load Ring + InFlight)"]
    R --> P
    M["Metrics Scraper (250ms /metrics)"] --> R
    P --> R0["Replica 0 (vLLM / llama-server + APC)"]
    P --> RN["Replica N (vLLM / llama-server + APC)"]
    R0 --> M
    RN --> M
    R0 --> PR["Prometheus + KEDA / Go Controller"]
    RN --> PR
    PR --> K8S["Kubernetes API (Scale + EndpointSlice Drain)"]
```

### 2.1 Data Plane (Go Reverse Proxy)
- **Endpoints:** `POST /v1/chat/completions`, `POST /v1/completions`, `GET /healthz`, `GET /metrics`.
- **Zero-Copy / Low-Alloc SSE Streaming:**
  - Custom `http.Transport` per pool: `DisableCompression: true` (prevents gzip buffering of SSE tokens), tuned `MaxIdleConnsPerHost`, `IdleConnTimeout: 90s`, and `ResponseHeaderTimeout` (bounds TTFT hangs without killing long decode streams).
  - Streams response bytes using `sync.Pool`-backed 4 KiB buffers and flushes via `http.Flusher` on every SSE frame delimiter (`\n\n`) so Time-Per-Output-Token (TPOT) incurs near-zero proxy jitter.
  - Instruments **TTFT** on the first non-empty `data:` SSE chunk (or response header for non-streaming) and **TPOT** across subsequent chunks.
- **Request Cancellation Propagation:**
  - Binds upstream requests to `r.Context()`. On client disconnect, the upstream TCP stream is immediately canceled, triggering backend decode abort (freeing KV blocks in vLLM/`llama-server`) and decrementing the router's optimistic in-flight counter via `defer`.
- **Canonical Prefix Extraction (Hot Path < 50 µs):**
  - Parses only `model`, `stream`, and `messages`/`prompt` via lightweight partial JSON unmarshaling (reusing raw request body bytes for upstream forwarding to avoid re-serialization).
  - Canonicalizes `messages` deterministically (`role + "\x00" + content + "\x1e"`, plus tool definitions if present) and slices into fixed **256-byte chunks** (~64 tokens, aligned to a multiple of vLLM's 16-token KV blocks).
  - Computes a chained 64-bit hash `H_k = xxhash64(H_{k-1} || chunk_k)` up to a configurable prefix budget (e.g., first 64 chunks = ~16 KiB / ~4k tokens).
  - *Tradeoff:* Byte-chunk hashing avoids running a BPE tokenizer on the router CPU (keeping routing overhead < 200 µs) at the cost of minor boundary drift if an early character changes. A `PrefixTokenizer` interface keeps exact token-block hashing pluggable.

### 2.2 Prefix-Aware + Load-Aware Routing Algorithm

#### State Structures
1. **Sharded Prefix Index (`PrefixStore`):**
   - Maps `chunk_hash (uint64) -> []ReplicaHit{replicaID, lastSeen}` using a fixed-capacity LRU per replica (default TTL `5m`, max entries `100k` to bound RAM to < 32 MiB).
   - For a request with prefix hashes `[H_0, ..., H_{m-1}]`, walks from longest prefix down to find each replica's longest matched prefix length `L(r) ∈ [0, m]`, yielding `prefix_match_ratio(r) = L(r) / m`.
2. **Telemetry Fusion (`ReplicaState`):**
   - Scrapes backend `/metrics` every `250ms` via a pluggable `MetricsAdapter`:
     - **vLLM:** `vllm:num_requests_waiting`, `vllm:num_requests_running`, `vllm:kv_cache_usage_perc`, `vllm:prefix_cache_hits_total` / `vllm:prefix_cache_queries_total`.
     - **`llama-server`:** `llamacpp:requests_deferred`, `llamacpp:requests_processing`, `llamacpp:kv_cache_usage_ratio`, `llamacpp:prompt_tokens_cached_total` / `llamacpp:prompt_tokens_total`.
   - Computes **effective load** by fusing scraped state with router-local atomic counters:  
     `eff_load(r) = max(scraped_running(r) + scraped_waiting(r), local_inflight(r))`  
     Eliminates stale-metric herd effects between 250ms scrapes.

#### Composite Scoring & Guardrails
For every healthy, non-draining replica `r`:
1. **Hard Admission Filter (Overload Guardrail):**
   - Exclude `r` from the primary candidate set if `kv_cache_usage(r) >= 0.90` (preemption cliff) OR `eff_load(r) > ceil(c * avg_eff_load)` where bounded-load factor `c = 1.25` (minimum cap `max(2, ceil(c * avg))`).
   - If *all* replicas fail the guardrail, fall back to least-loaded replica (or return `429 Too Many Requests` if `max_queue_depth` is exceeded).
2. **Scoring Function (on eligible replicas):**
   `Score(r, q) = w_prefix * match_ratio(r, q) - w_queue * (eff_load(r) / max(1, max_load)) - w_kv * kv_usage(r)`  
   Default weights: `w_prefix = 0.55`, `w_queue = 0.30`, `w_kv = 0.15` (evaluated in ablations).
3. **Edge-Case Handling:**
   - **Cold-Start (`match_ratio == 0`):** Bounded-load consistent hashing keyed on `H_0` (system prompt hash) so shared prompts converge on the same replica immediately.
   - **Eviction Approximation:** TTL + LRU cap, plus a decay penalty on `match_ratio(r)` when `kv_cache_usage(r) > 0.85`.
   - **Hot-Prefix Thundering Herd:** Primary warm replica absorbs up to `ceil(1.25 * avg_load)` and `kv_usage < 0.90`; excess deterministically spills to the **next replica on the consistent hash ring**, creating a second warm copy rather than thrashing all `N` replicas.

### 2.3 Autoscaling Loop (Kubernetes + Prometheus)
- **Router Metrics Exported (`/metrics`):**
  - `kvrouter_ttft_seconds`, `kvrouter_tpot_seconds`, `kvrouter_routing_overhead_seconds` (histograms)
  - `kvrouter_prefix_match_ratio` (histogram), `kvrouter_inflight_requests{replica}` (gauge)
  - `kvrouter_route_decisions_total{strategy="prefix_hit|consistent_hash|load_spillover|fallback"}` (counter)
- **Scaling Policy (KEDA `ScaledObject` backed by Prometheus, or lightweight `client-go` controller):**
  - **Dual triggers:** `avg(vllm:num_requests_waiting) > 2` OR `avg(vllm:kv_cache_usage_perc) > 0.78`.
  - **Anti-Thrashing:** fast scale-up (`pollingInterval: 15s`, `stabilizationWindowSeconds: 30`, max +2/min), slow scale-down (`stabilizationWindowSeconds: 300`, max -1/min), `minReplicaCount: 1`.
- **Graceful Scale-Down & Topology Sync:**
  - Watches K8s `EndpointSlice` (`client-go` informer); marks `Terminating` pods `Draining` immediately, removes their `PrefixStore` entries, and lets in-flight SSE streams finish cleanly.

---

## 3. Local Zero-Cost Dev & Benchmark Plan

### 3.1 Apple Silicon Native ($0, Real KV Cache)
Run 3–4 local `llama-server` replicas (Metal GPU) with `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` (~1 GB RAM each):
```bash
for i in 0 1 2 3; do
  llama-server -m ./models/qwen2.5-1.5b-q4_k_m.gguf \
    --port $((8081 + i)) --parallel 4 --ctx-size 8192 \
    --metrics --cache-reuse 256 &
done
```

### 3.2 `kind` Cluster + Deterministic `mock-llm` ($0, Full K8s + Autoscaler)
Go `mock-llm` container implementing `/v1/chat/completions` (SSE) + `/metrics` (vLLM format) with an exact in-memory LRU KV-block cache (16-token blocks), prefill latency proportional to uncached tokens, and queueing/preemption when capacity is exceeded.

### 3.3 Deterministic Go Load Generator (`kvbench`)
Seeded workloads comparing `round-robin` vs. `least-connections` vs. `prefix-only` (ablation) vs. `prefix+load`:
1. **Shared-System-Prompt (Agent/RAG):** Zipfian (`s=1.2`) across 16 system prompts (1.5k–3k tokens) + unique 150-token queries.
2. **Multi-Turn Chat:** 40 concurrent sessions, 6 turns each.
3. **Hot-Prefix Thundering Herd:** 60% of traffic hitting 1 shared 2k-token prompt simultaneously.

### 3.4 Optional $5 Spot GPU Validation (Real vLLM)
1× L40S or A100-80GB (~$1/hr, < $5 total) running 2–4 `vllm serve Qwen/Qwen2.5-7B-Instruct --enable-prefix-caching` replicas to validate real PagedAttention APC hit rates and CUDA TTFT improvements.

---

## 4. Verification & Correctness Strategy
- **Concurrency & Leak Safety:** `go test -race ./...` + `go.uber.org/goleak`.
- **Property Tests (`pgregory.net/rapid`) with injected `Clock`:**
  - Bounded-load invariant (never picks overloaded replica if any healthy under-cap replica exists)
  - Memory bound invariant (`PrefixStore` never exceeds `MaxEntries`)
  - TTL eviction & determinism invariants
- **Chaos Tests:** mid-SSE replica crash, stale/500 `/metrics`, client disconnect mid-decode (`< 10ms` upstream cancel propagation).

---

## 5. Phased Milestones

| Phase | Timeline | Deliverables | Exit Criteria |
| :--- | :--- | :--- | :--- |
| **Phase 1: Core Data Plane & Router** | Weeks 1–2 | Go SSE proxy, 256B prefix extractor, sharded LRU/TTL `PrefixStore`, bounded-load composite scorer, `mock-llm`, `kvbench`, race + property + chaos tests | `go test -race ./...` green; P99 routing overhead < 200 µs; `prefix+load` beats RR & least-conn on P95 TTFT |
| **Phase 2: Real Backends, K8s & Autoscaler** | Week 3 | vLLM & `llama-server` metrics adapters, Prometheus/Grafana dashboards, `kind` manifests, `EndpointSlice` watcher + graceful drain, KEDA `ScaledObject` | Queue/KV scale-up verified, zero dropped SSE streams on drain, Apple Silicon `llama-server` benchmark complete |
| **Phase 3: GPU Validation & Polish** | Week 4 | Optional $5 spot-GPU vLLM run, ablation charts, reproducible `make bench` & `README.md` | Published repo with reproducible benchmarks & design doc |

### Target Resume Bullets (Once Benchmarked)
- Built **`kvrouter`**, a prefix-aware LLM inference router and KV-cache autoscaler in **Go** and **Kubernetes**, combining sharded chunked-prefix hashing, bounded-load consistent hashing, and live vLLM/`llama.cpp` `/metrics` scraping to cut **P95 TTFT by [X%]** and boost **KV-cache hit rate from [Y%] to [Z%]** vs. least-connections at **<200 µs** P99 routing overhead.
- Engineered zero-copy OpenAI SSE streaming with context cancellation propagation, `EndpointSlice`-driven graceful draining, and KEDA/Prometheus autoscaling, validated with `go test -race`, property-based bounded-load invariants, and mid-stream fault-injection tests across `kind` and multi-replica vLLM deployments.
