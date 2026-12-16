# `kvrouter` — Prefix-Aware LLM Inference Router & KV-Cache Autoscaler

A single-binary, zero-dependency **Go** L7 reverse proxy and **Kubernetes + KEDA** autoscaling stack that routes OpenAI-compatible LLM inference requests by **KV-cache prefix locality** while guarding against tail-latency hotspotting via **bounded-load consistent hashing** and live **vLLM / `llama.cpp` telemetry fusion**.

---

## Why `kvrouter`?

Standard L7 load balancers (round-robin, least-connections, Kubernetes `Service`) are **KV-cache blind**: they scatter multi-turn conversations and shared RAG/agent system prompts across replicas, forcing redundant prefill compute and wasting GPU HBM on duplicate KV blocks. Conversely, naive prefix-only affinity creates **thundering-herd hotspots** when a popular system prompt saturates one replica's queue or KV cache.

`kvrouter` resolves both failure modes in **~15 µs** of hot-path routing overhead:
- **64-way sharded LRU/TTL prefix index** over chained 64-bit xxHash64 block hashes (`256B` chunks, zero-alloc hashing, strict memory cap).
- **Multi-signal composite scorer** combining longest matched prefix ratio, optimistic local in-flight count fused with scraped backend queue depth (`eff_load = max(running + waiting, local_inflight)`), and KV-cache pressure (`vllm:gpu_cache_usage_perc` / `llamacpp:kv_cache_usage_ratio`).
- **Hard admission guardrails + deterministic ring spillover**: when a warm replica exceeds `kv_cache_usage >= 0.90` or `eff_load > ceil(1.25 * avg_load)`, excess traffic spills deterministically to the **next replica on the consistent hash ring**, creating a second warm copy instead of thrashing all `N` replicas.
- **Pooled-buffer OpenAI SSE streaming proxy**: `DisableCompression: true`, `sync.Pool`-backed 4 KiB buffers, immediate `http.Flusher` flush on every `\n\n` SSE frame, context cancellation propagation (aborts upstream decode on client disconnect), and transparent pre-first-byte retry on `503` / connection-refused.
- **Embedded live observability Web UI (`GET /ui` & `GET /api/stats`)**: Zero-dependency HTML/JS dashboard embedded via `//go:embed` showing per-replica KV-cache usage, queue depth, in-flight SSE streams, prefix hit rates, TTFT P50/P95/P99 latency, and routing decision breakdowns in real time.
- **Zero-dependency Kubernetes `EndpointSlice` discovery (`internal/discovery`)**: Watches `discovery.k8s.io/v1` `EndpointSlices` directly over stdlib HTTPS (with projected ServiceAccount token rotation, 410 relist recovery, and exponential backoff), gracefully draining terminating/not-ready pods out of the hash ring and `PrefixStore` without dropping in-flight SSE streams.
- **Real local & GPU model support (`vLLM`, `llama-server`, `ollama`)**: Validated end-to-end against live `vLLM` (NVIDIA T4 GPU) as well as OpenAI-compatible `llama.cpp` (`llama-server`) and `ollama` backends (`scripts/demo_llama.sh`, `scripts/bench_real.sh`).
- **KV-cache pressure autoscaling**: Kubernetes Helm chart with Prometheus `ServiceMonitor` and KEDA `ScaledObject` scaling inference pods on `vllm:gpu_cache_usage_perc` and `vllm:num_requests_waiting` (with fast scale-up and 300s anti-thrashing scale-down) rather than CPU utilization.

---

## Architecture

```mermaid
flowchart LR
    C["OpenAI Clients (SSE / JSON)"] --> P["HTTP/SSE Proxy (Go)"]
    P --> E["Prefix Extractor (256B xxHash64 Chain)"]
    E --> R["Composite Router (64-Shard LRU/TTL + Bounded-Load Ring)"]
    R --> P
    M["Metrics Scraper (250ms /metrics)"] --> R
    P --> R0["Replica 0 (vLLM / llama-server / mockvllm)"]
    P --> RN["Replica N (vLLM / llama-server / mockvllm)"]
    R0 --> M
    RN --> M
    R0 --> PR["Prometheus + KEDA ScaledObject"]
    RN --> PR
    PR --> K8S["Kubernetes API (KV/Queue-Driven Scale)"]
```

---

## Benchmarks

### Real-Hardware Benchmark — 2× `vLLM` on 1× NVIDIA T4 (Colab)
Reproducible via [`benchmarks/colab_t4_vllm.ipynb`](benchmarks/colab_t4_vllm.ipynb). Two live `vLLM` replicas (`Qwen/Qwen2.5-0.5B-Instruct`, `--enable-prefix-caching`, `--gpu-memory-utilization 0.42`, `--max-model-len 4096`) sharing one NVIDIA T4 (16 GB VRAM), warmed up prior to timing, with a unique prefix namespace per policy (8 shared ~2.4k-token system prompts, Zipf-like skew), `192` streaming requests per policy (`768` total) at concurrency `12`, `-bounded-load 1.8` (single run):

| Policy | vLLM KV Hit % | P50 TTFT | P95 TTFT | P99 TTFT | Throughput (req/s) | Errors | Spillovers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `least-connections` | 93.3% | 191.4ms | 645.7ms | 1102.0ms | 16.1 | 0 | 0 |
| `round-robin` | 92.7% | **161.5ms** | 651.3ms | 1373.9ms | 14.7 | 0 | 0 |
| `prefix-only` | **96.4%** | 189.6ms | **365.6ms** | **467.8ms** | **16.6** | 0 | 0 |
| `prefix+load` | 94.8% | 178.2ms | 387.8ms | 825.2ms | 16.0 | 0 | 1 |

- Both prefix-aware policies cut real-GPU **P95 TTFT by 40–43%** (`645.7–651.3ms → 365.6–387.8ms`) and **P99 TTFT by 25–66%** (`1102–1374ms → 468–825ms`) across `768` live streaming requests with `0` errors.
- Note: both replicas shared one physical T4 GPU (single run with `-bounded-load 1.8`), so aggregate throughput is bounded by single-GPU SM/HBM contention while TTFT reflects real `vLLM` prefix-cache reuse.
- **2× Dedicated NVIDIA T4 GPU Benchmark (Kaggle):** For isolated per-replica GPU contention, KV eviction stress (`48` distinct ~2.4k-token prompts, `--num-gpu-blocks-override 1500`), 3-seed concurrency sweeps, and a 3×3 threshold sensitivity grid on two separate T4 GPUs, see [`benchmarks/kaggle_t4x2_vllm.ipynb`](benchmarks/kaggle_t4x2_vllm.ipynb).

---

### Deterministic Multi-Replica Simulator (`make bench-e2e`)
Reproducible offline in ~6.5 seconds via `make bench-e2e` (`go run ./cmd/bench -scenario=all`) on 4 finite-KV-cache `mockvllm` replicas streaming real OpenAI SSE responses through `kvrouter`.

#### Scenario A — Shared-Prefix Multi-Turn / RAG
Zipfian (`s = 1.2`) across 16 shared system prompts (~3–4 KiB each) + unique per-request user queries (`Replicas: 4 | Requests: 160 | Concurrency: 12 | Seed: 42`).

| Policy | KV Hit Rate | P50 TTFT | P95 TTFT | P99 TTFT | Throughput (req/s) | Errors | Spillovers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `round-robin` | 42.6% | 65.4ms | 136.2ms | 148.2ms | 148.6 | 0 | 0 |
| `least-connections` | 44.9% | 64.8ms | 125.4ms | 141.3ms | 163.8 | 0 | 0 |
| `prefix-only` | 75.1% | 60.8ms | 103.5ms | 156.7ms | 193.2 | 0 | 0 |
| **`prefix+load`** | **65.7%** | **33.9ms** | **88.9ms** | **137.8ms** | **220.4** | **0** | **11** |

- **vs. `least-connections`:** **-47.7% P50 TTFT**, **-29.1% P95 TTFT**, **+20.8 pp KV hit rate**, **+34.6% throughput**.
- **vs. `round-robin`:** **-34.7% P95 TTFT**, **+23.1 pp KV hit rate**, **+48.3% throughput**.

#### Scenario B — Hot-Prefix Burst / Saturation
70% of concurrent traffic hitting 1 shared system prompt simultaneously at concurrency > single-replica capacity (`Replicas: 4 | Requests: 120 | Concurrency: 16 | Seed: 42`).

| Policy | KV Hit Rate | P50 TTFT | P95 TTFT | P99 TTFT | Throughput (req/s) | Errors | Spillovers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `round-robin` | 66.5% | 51.0ms | 108.6ms | 124.9ms | 156.7 | 0 | 0 |
| `least-connections` | 64.2% | 54.6ms | 112.3ms | 123.0ms | 148.8 | 0 | 0 |
| `prefix-only` | 68.8% | 67.7ms | 186.9ms | 240.7ms | 94.6 | 81 | 0 |
| **`prefix+load`** | **77.8%** | **58.3ms** | **121.9ms** | **127.9ms** | **139.2** | **0** | **12** |

- **vs. `prefix-only`:** **-46.9% P99 TTFT** (127.9ms vs 240.7ms), **0 errors vs 81 HTTP 503s**, **+47.1% throughput**, and the **highest KV hit rate (77.8%)** via deterministic ring spillover.

#### Router KV Prediction Accuracy (`prefix+load`)
Comparing `kvrouter`'s local approximate byte-chunk prefix predictor (`kvrouter_prefix_match_ratio_sum / _count`) against actual backend KV-block cache hit rates (`PrefixHits / PrefixQueries`):

| Scenario | Router Predicted KV Hit % | Actual Backend KV Hit % | Delta |
| --- | ---: | ---: | ---: |
| Scenario A — Shared-Prefix Multi-Turn / RAG | 71.6% | 64.6% | +7.0 pp |
| Scenario B — Hot-Prefix Burst / Saturation | 77.5% | 79.4% | -1.9 pp |

#### Multi-Seed Concurrency Sweep (3 Seeds)
Reproducible via `go run ./cmd/bench -sweep=concurrency` on Scenario B (Hot-Prefix Burst, `Replicas: 4 | Requests/run: 80 | Seeds: [1, 2, 3] | Transport: inmem`):

| Concurrency | Policy | P95 TTFT Mean (Min–Max) | Errors (Mean) | Spillovers (Mean) |
| ---: | --- | ---: | ---: | ---: |
| 4 | `least-connections` | 65.3ms (65.1–65.4ms) | 0.0 | 0.0 |
| 4 | `prefix-only` | 63.8ms (61.4–65.0ms) | 0.0 | 0.0 |
| 4 | `prefix+load` | 63.6ms (61.5–64.8ms) | 0.0 | 2.7 |
| 8 | `least-connections` | 67.8ms (66.5–68.5ms) | 0.0 | 0.0 |
| 8 | `prefix-only` | 138.7ms (132.6–142.8ms) | 0.0 | 0.0 |
| 8 | `prefix+load` | 67.2ms (66.4–68.6ms) | 0.0 | 4.7 |
| 12 | `least-connections` | 76.9ms (74.5–79.5ms) | 0.0 | 0.0 |
| 12 | `prefix-only` | 178.9ms (137.4–200.7ms) | 42.0 | 0.0 |
| 12 | `prefix+load` | 77.8ms (76.1–79.6ms) | 0.0 | 6.7 |
| 16 | `least-connections` | 115.1ms (108.8–122.5ms) | 0.0 | 0.0 |
| 16 | `prefix-only` | 183.9ms (174.7–195.8ms) | 49.0 | 0.0 |
| 16 | `prefix+load` | 123.2ms (121.8–125.5ms) | 0.0 | 9.3 |
| 24 | `least-connections` | 152.0ms (140.7–167.7ms) | 0.0 | 0.0 |
| 24 | `prefix-only` | 222.2ms (192.1–237.2ms) | 57.7 | 0.0 |
| 24 | `prefix+load` | 160.7ms (141.5–190.7ms) | 5.0 | 11.7 |
| 32 | `least-connections` | 196.7ms (195.3–198.7ms) | 1.3 | 0.0 |
| 32 | `prefix-only` | 210.5ms (194.1–242.3ms) | 58.3 | 0.0 |
| 32 | `prefix+load` | 209.3ms (191.8–242.0ms) | 38.3 | 17.3 |

#### 3×3 Threshold Sensitivity Sweep (`prefix+load`)
Reproducible via `go run ./cmd/bench -sweep=thresholds` on Scenario B (`Replicas: 4 | Requests/run: 120 | Concurrency: 16 | Seed: 42 | Transport: inmem`):

| KV Threshold | Bounded Load | KV Hit Rate | P95 TTFT | P99 TTFT | Errors | Spillovers |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.80 | 1.25 | 72.7% | 123.0ms | 128.4ms | 0 | 53 |
| 0.80 | 1.50 | 71.8% | 135.3ms | 182.5ms | 0 | 62 |
| 0.80 | 1.80 | 72.1% | 142.2ms | 190.3ms | 35 | 64 |
| 0.90 | 1.25 | 68.8% | 122.9ms | 137.7ms | 0 | 69 |
| 0.90 | 1.50 | 74.1% | 127.3ms | 143.4ms | 0 | 53 |
| 0.90 | 1.80 | 73.1% | 167.3ms | 236.2ms | 2 | 58 |
| 0.95 | 1.25 | 74.9% | 126.1ms | 131.1ms | 0 | 55 |
| 0.95 | 1.50 | 72.6% | 132.2ms | 183.3ms | 0 | 56 |
| 0.95 | 1.80 | 74.0% | 171.4ms | 190.8ms | 9 | 46 |

### Hot-Path Microbenchmarks (Apple M3 Pro, Go 1.24)
Reproduce with `make bench`:

| Operation | Latency | Allocations |
| --- | ---: | ---: |
| `BenchmarkExtract` (JSON parse + canonicalize + 256B xxHash64 chain) | `13.8 µs/op` | `8632 B/op`, `24 allocs` |
| `BenchmarkRoute/WarmPrefixHit` (64-shard match + composite score) | `1.36 µs/op` | `768 B/op`, `4 allocs` |
| `BenchmarkRoute/ColdStartConsistentHash` (bounded-load ring lookup) | `0.48 µs/op` | `512 B/op`, `2 allocs` |
| `BenchmarkStoreRecord` (sharded LRU touch/insert) | `0.18 µs/op` | `0 B/op`, `0 allocs` |

Combined hot-path routing overhead: **~15.2 µs** (13× below the 200 µs P99 target).

---

## Related Work & Tradeoffs

| System | Architecture & Runtime | KV-Cache Awareness | What `kvrouter` Does Differently | What They Do Better |
| --- | --- | --- | --- | --- |
| **`kvrouter` (this repo)** | Single Go binary, zero external Go deps, embedded UI & K8s `EndpointSlice` watcher | 64-shard byte-chunk xxHash64 LRU/TTL predictor + scraped `/metrics` KV pressure | Minimal operational footprint (no Envoy, Redis, or CRDs required); deterministic consistent-hash ring spillover on hot-prefix bursts; backend-agnostic (`vLLM`, `llama-server`, `ollama`). | — |
| **`llm-d` + K8s GAIE (EPP)** | Envoy Gateway + Kubernetes Gateway API Inference Extension (`EndpointPicker`) | Token-level prefix indexing + vLLM KV-cache event streaming + LoRA/SLO routing | No Envoy/Gateway API control-plane dependency; ~15 µs in-process L7 proxy + router in one binary. | Exact KV-cache residency via vLLM KV-events, disaggregated prefill/decode (P/D) scheduling, LoRA-aware routing, native K8s Gateway API integration. |
| **`vLLM Production Stack`** | Python/K8s router + Helm stack tightly coupled to vLLM | Prefix-aware + session/round-robin routing with vLLM metrics | Pure Go hot path (low GC/tail latency, zero Python GIL), deterministic bounded-load spillover, supports `llama.cpp`/`ollama` alongside vLLM. | Deep vLLM ecosystem integration, LMCache / KV-offload coordination, multi-model routing out of the box. |
| **`SGLang Router`** | Rust data-parallel router for SGLang / RadixAttention | Radix-tree cache-aware routing + load balancing | Backend-agnostic HTTP/SSE proxy with K8s `EndpointSlice` discovery and KEDA autoscaling; works with any OpenAI-compatible server. | Exact radix-tree prefix tracking aligned with SGLang's RadixAttention, disaggregated P/D support, ultra-low-overhead Rust runtime. |
| **`ByteDance AIBrix`** | Kubernetes control plane + Envoy/Gateway plugins + distributed KV-cache engine | Distributed KV-cache registry + prefix/load-aware routing | Zero-dependency single binary with no control-plane CRDs or external cache-transfer cluster required. | Cross-node KV-cache migration/offloading, multi-tenant autoscaling, LoRA management, fleet-scale GPU orchestration. |
| **`NVIDIA Dynamo`** | Distributed Rust/Python inference serving framework (NATS/etcd + KVBM) | Exact KV-block event tracking across workers + KV Block Manager | Lightweight standalone proxy that drops in front of existing OpenAI-compatible servers without adopting a full serving runtime. | Disaggregated prefill/decode (P/D) with NIXL RDMA KV transfer, exact block-level KV event tracking, dynamic GPU worker scheduling. |

In short, `kvrouter` intentionally trades **exact engine-level KV-cache event streams and disaggregated P/D** for a **single-binary, zero-dependency Go router** with deterministic bounded-load ring spillover that can be dropped in front of any `vLLM`, `llama-server`, or `ollama` fleet in minutes.

---

## Formal Verification & CI

- **Formal Z3 Invariant Proofs ([`scripts/verify_formal.py`](scripts/verify_formal.py)):** Models the exact routing and cache formulas from `internal/router/router.go`, `internal/router/ring.go`, and `internal/prefix/store.go` in Z3 SMT to prove 5 core invariants (with non-vacuity `sat` checks on premises and `unsat` on negated invariants):
  1. **Hard KV-Cache Guardrail** (`KVThreshold = 0.90` admission gate)
  2. **Bounded-Load Cap** (`loadCap = max(MinBoundedCap, ceil(1.25 * avgLoad))`)
  3. **Composite Score Monotonicity** (`0.55*match - 0.30*normLoad - 0.15*kv` + `KVDecayThreshold = 0.85` decay monotonicity)
  4. **Prefix Store Memory Bound** (inductive LRU/eviction bound + 64-shard capacity partition)
  5. **Spillover Termination** (`GetN` target clamp, wrap-around bounds, no duplicate replicas, `<= R` step termination)
  ```bash
  python3 scripts/verify_formal.py --require-z3   # requires pip install z3-solver
  ```
- **GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):** Runs 4 automated gates on every push and PR:
  - `go-quality`: `gofmt`, `go vet`, strict `golangci-lint` (`.golangci.yml`), and `go test -race -count=1 ./...`
  - `fuzz-and-bench`: `make fuzz FUZZTIME=5s` + `make bench-e2e` asserting `0` errors on `prefix+load` in both scenarios
  - `helm-lint`: `helm lint` + `helm template` validation for `deploy/helm/kvrouter`
  - `formal-z3`: installs `z3-solver` and runs `python3 scripts/verify_formal.py --require-z3`

---

## Quickstart

### 1. Run Tests, Race Detector, Linter, Fuzzers & End-to-End Benchmarks
```bash
make vet
make lint
make race
make fuzz          # Go native fuzzing: FuzzExtract & FuzzMetricsParse
make bench
make bench-e2e
```
Chaos & goroutine-leak tests (`internal/proxy/chaos_test.go`) run as part of `make race`, verifying mid-SSE replica crashes, hung upstream header timeouts, flapping health/drain transitions, and KV-cache saturation bursts with zero goroutine leaks.

### 2. Run Locally Against 4 Mock vLLM Replicas
```bash
make build

# Terminal 1: launch 4 deterministic mock vLLM replicas on :8081..:8084
./bin/mockvllm -replicas 4 -base-port 8081 -max-blocks 512

# Terminal 2: launch kvrouter on :8080
./bin/kvrouter \
  -listen :8080 \
  -backends http://127.0.0.1:8081,http://127.0.0.1:8082,http://127.0.0.1:8083,http://127.0.0.1:8084 \
  -strategy prefix+load

# Terminal 3: send a streaming OpenAI chat completion request
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5-7b","stream":true,"messages":[{"role":"system","content":"You are a helpful assistant."},{"role":"user","content":"Hello!"}]}'

# Open the embedded live observability dashboard
open http://127.0.0.1:8080/ui
# Or query the JSON stats / Prometheus metrics directly
curl -s http://127.0.0.1:8080/api/stats
curl -s http://127.0.0.1:8080/metrics | grep kvrouter_
```

### 3. Run Locally Against Real Models (`llama-server` or `ollama`)
```bash
# Multi-replica llama-server + kvrouter demo (requires llama-server & a local GGUF model)
MODEL=/path/to/model.gguf make demo-llama
make demo-llama-down

# Benchmark kvrouter across strategies against live llama-server or ollama backends
./scripts/bench_real.sh --help
```

### 4. Deploy on Kubernetes with Dynamic `EndpointSlice` Discovery + KEDA
```bash
# Run in-cluster with zero-dep EndpointSlice watch & graceful SSE draining:
./bin/kvrouter \
  -listen :8080 \
  -discovery k8s \
  -k8s-namespace inference \
  -k8s-service vllm-headless \
  -k8s-port 8000 \
  -strategy prefix+load

# Or deploy via Helm + KEDA:
helm upgrade --install kvrouter ./deploy/helm/kvrouter \
  --namespace inference --create-namespace \
  --set router.backends="{http://vllm-0.vllm-headless:8000,http://vllm-1.vllm-headless:8000}" \
  --set keda.enabled=true
```
See [deploy/helm/README.md](deploy/helm/README.md) for full Helm and KEDA configuration details.

---

## Repository Layout

```text
.
├── .github/workflows/
│   └── ci.yml          # GitHub Actions CI (go-quality, fuzz-and-bench, helm-lint, formal-z3)
├── .golangci.yml       # Strict golangci-lint configuration (errcheck, govet, staticcheck, noctx, ...)
├── benchmarks/
│   ├── colab_t4_vllm.ipynb    # Real-GPU 2x vLLM on 1x T4 (Colab) benchmark notebook
│   └── kaggle_t4x2_vllm.ipynb # Real-GPU 2x vLLM on 2x T4 (Kaggle) eviction, burst & sweep notebook
├── cmd/
│   ├── bench/          # Deterministic end-to-end workload, prediction accuracy & sweep harness
│   ├── kvrouter/       # Production L7 prefix-aware router binary
│   └── mockvllm/       # Multi-replica LRU KV-cache + SSE vLLM simulator
├── internal/
│   ├── clock/          # Injected Clock / FakeClock for deterministic TTL & scraper tests
│   ├── discovery/      # Static & zero-dep Kubernetes EndpointSlice watch + graceful SSE drain
│   ├── metrics/        # Zero-dep Prometheus registry + vLLM / llama.cpp scraper + FuzzMetricsParse
│   ├── mockvllm/       # Finite-capacity LRU KV-block cache & HTTP/SSE replica simulator
│   ├── prefix/         # Pure-Go xxHash64, canonical extractor, 64-shard LRU/TTL store + FuzzExtract
│   ├── proxy/          # Zero-copy SSE streaming proxy, real-backend tests, chaos & leak tests
│   ├── router/         # Consistent hash ring, telemetry fusion, bounded-load composite scorer
│   └── ui/             # Embedded live observability Web UI (GET /ui) & JSON feed (GET /api/stats)
├── scripts/
│   ├── bench_real.sh   # Real-model (llama-server / ollama) strategy comparison benchmark
│   ├── bench_client.py # Stdlib-only streaming OpenAI benchmark client
│   ├── demo_llama.sh   # Local multi-replica llama-server + kvrouter demo script
│   ├── ollama_shim.py  # Lightweight Prometheus /metrics shim for bare ollama backends
│   └── verify_formal.py # Z3 SMT formal proofs for 5 routing & prefix-store invariants
├── deploy/helm/kvrouter/  # Helm chart (Deployment, Service, ServiceMonitor, KEDA ScaledObject)
└── Makefile
```
