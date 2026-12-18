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
- **Real local & GPU model support (`vLLM`, `llama-server`, `ollama`)**: Validated end-to-end against live `vLLM` (4× isolated NVIDIA L4 and 2× NVIDIA T4 GPUs) as well as OpenAI-compatible `llama.cpp` (`llama-server`) and `ollama` backends (`scripts/demo_llama.sh`, `scripts/bench_real.sh`).
- **KV-cache pressure autoscaling**: Kubernetes Helm chart with Prometheus `ServiceMonitor`/`PodMonitor` and a KEDA `ScaledObject` scaling inference pods on fleet-wide requests in flight (`vllm:num_requests_running` + `vllm:num_requests_waiting`) and `vllm:kv_cache_usage_perc` rather than CPU utilization, with fast scale-up and 300s anti-thrashing scale-down. Verified end to end on kind by `make e2e-kind` (see section 4).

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

### Real-Hardware Benchmark — 4× Isolated `vLLM` Replicas on 4× NVIDIA L4 (Modal, 5 paired seeds)
Reproduce with [`scripts/modal_bench.py`](scripts/modal_bench.py) (runner) and [`scripts/analyze_bench.py`](scripts/analyze_bench.py) (statistics). Four `vLLM 0.35.0` replicas (`Qwen/Qwen2.5-3B-Instruct`, `--enable-prefix-caching`, `--num-gpu-blocks-override 1500` ≈ 24k KV tokens/replica), **1 replica per physical L4**, behind `kvrouter`. Closed loop at **128 concurrent streaming requests**, **3,000 requests per run** (first 400 excluded as warmup), output length uniform 16–64 tokens, 96 distinct ~1.94k-token system prompts. Every policy receives the **identical seeded request trace** (paired design); policy order follows a Latin square across seeds. Per-request logs, per-replica vLLM counters and the full analysis are in [`benchmarks/results/l4x4/final_l4x4_c128_audited/`](benchmarks/results/l4x4/final_l4x4_c128_audited/) ([`summary.md`](benchmarks/results/l4x4/final_l4x4_c128_audited/summary.md)).

**Statistics:** each comparison is computed per seed on the same workload, then tested across the 5 seeds with a paired t-test (Holm-corrected over 8 pre-registered primary comparisons, 95% t-intervals). An exact sign-flip test is reported as a robustness check; with 5 seeds it cannot go below p = 0.0625, and every primary effect has the same sign on **5/5 seeds**. All runs: **0 errors, 0 vLLM preemptions**.

#### Scenario A — Shared-Prefix RAG (Zipf `s = 1.1` over 96 prompts) — mean `[min–max]` over 5 seeds

| Policy | P50 TTFT | P95 TTFT | P99 TTFT | Throughput (req/s) | KV hit (tokens) | Uncached prefill tokens / req |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `least-connections` | 192ms `[166–219]` | 588ms `[575–603]` | 802ms | 43.7 | 83.2% | 326 |
| `round-robin` | 187ms `[178–197]` | 589ms `[569–605]` | 821ms | 41.7 | 83.1% | 328 |
| `prefix-only` | 201ms `[154–306]` | 324ms `[271–386]` | 451ms | 49.1 `[37.0–58.2]` | 98.3% | 33 |
| **`prefix+load`** | **140ms** `[139–141]` | **182ms** `[176–185]` | **374ms** | **66.7** `[66.3–67.5]` | **98.3%** | **34** (−89.7% vs RR) |

#### Scenario B — 70% Hot-Prompt Burst — mean `[min–max]` over 5 seeds

| Policy | P50 TTFT | P95 TTFT | P99 TTFT | Throughput (req/s) | KV hit (tokens) | Replica share % |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `least-connections` | 144ms | 380ms `[377–385]` | 585ms | 56.8 | 92.7% | 25 / 25 / 25 / 25 |
| `round-robin` | 146ms | 397ms `[382–421]` | 580ms | 53.8 | 92.7% | 25 / 25 / 25 / 25 |
| `prefix-only` | 370ms | 476ms `[404–574]` | 682ms | 30.0 `[27.0–31.1]` | 97.4% | 36 / 26 / 19 / 20 (per-run hot replica up to 75%) |
| **`prefix+load`** | 145ms | **310ms** `[283–340]` | **387ms** | **65.3** `[63.1–66.6]` | **97.3%** | 23 / 25 / 26 / 27 |

#### Pre-registered primary comparisons (`prefix+load` vs. baseline, paired over 5 seeds)

| Scenario | Metric | Comparison | Effect | 95% CI | Holm p |
| --- | --- | --- | ---: | --- | ---: |
| B | P95 TTFT | vs `round-robin` | **−22.0%** | [−30.1, −12.9]% | 0.007 |
| B | P95 TTFT | vs `prefix-only` | **−34.5%** | [−46.7, −19.4]% | 0.007 |
| B | Throughput | vs `round-robin` | **+21.4%** | [+17.5, +25.5]% | 0.0003 |
| A | P95 TTFT | vs `round-robin` | **−69.2%** | [−70.4, −68.0]% | < 0.0001 |
| A | KV hit (tokens) | vs `round-robin` | **+15.2 pp** | [+14.3, +16.1] pp | < 0.0001 |
| B | KV hit (tokens) | vs `round-robin` | **+4.6 pp** | [+4.4, +4.8] pp | < 0.0001 |
| A | Uncached prefill tokens / req | vs `round-robin` | **−89.7%** | [−90.6, −88.8]% | < 0.0001 |
| B | Uncached prefill tokens / req | vs `round-robin` | **−62.9%** | [−64.4, −61.4]% | < 0.0001 |

- **Prefix affinity without the hotspot:** in the 70% hot-prompt burst, `prefix-only` matches `prefix+load`'s cache hit rate but piles traffic onto one GPU and its throughput collapses to 30 req/s. `prefix+load` keeps the same hit rate, spreads load evenly via bounded-load spillover, and delivers **+118% throughput** and **−35% P95 TTFT** vs. `prefix-only`.
- **vs. KV-blind balancers:** in the eviction-heavy RAG workload, `prefix+load` cuts P95 TTFT by **69%** and raises throughput by **60%** vs. `round-robin` (exploratory, uncorrected: −69% P95 and +53% throughput vs. `least-connections`), because it computes **~90% fewer uncached prefill tokens** per request.
- **Router prediction accuracy:** the router's byte-chunk prefix predictor tracked vLLM's measured prefix-cache hit rate within **0.9 pp** (this includes a ~1–3 pp structural offset from 256-byte chunks vs. 16-token blocks, equal across policies).
- **Caveats:** a single model size (3B), GPU type and concurrency level (128); "uncached prefill tokens" counts vLLM's first admission of each request (post-preemption re-prefill is excluded, and there were no preemptions). Exploratory comparisons and full per-seed values are in [`summary.md`](benchmarks/results/l4x4/final_l4x4_c128_audited/summary.md).

#### Benchmark-harness bugs found and fixed before these numbers
Three independent audits of the harness (one Sonnet-class, two Opus) preceded this run. The most consequential findings:
1. **Client-side queueing artifact:** the original Python benchmark client (`httpx`) stalled for seconds when ~100+ streaming requests shared keep-alive connections to one host. Behind `kvrouter` this produced periodic "convoy" bursts (P95 TTFT ≈ 6 s for every policy). Proven locally against mock replicas (P50 1.1 s → 17 ms with `aiohttp`, same router and backends); inference traffic now uses `aiohttp`.
2. **Policy-dependent prompt length:** the policy name leaked into the per-run prompt tag, shifting KV-block alignment for one policy. Tags are now fixed-width and policy-independent, and the analyzer asserts equal tokenized prompt length across policies.
3. **Anti-conservative statistics:** a percentile bootstrap over 5 seeds produced 11–17% false positives at nominal 5% in simulation; replaced by the seed-level paired t-test above.
4. **Router fix:** a single slow `/metrics` scrape (2 s timeout) marked a replica unhealthy and removed it from routing; replicas are now ejected only after 3 consecutive failed scrapes (`internal/router/replica.go`, with tests).

### Earlier Real-Hardware Benchmark — 2× Isolated `vLLM` Replicas on 2× NVIDIA T4 (Kaggle)
> **Superseded by the 4× L4 results above.** These single-session numbers were measured with the earlier `httpx`-based client (see harness bug #1; its effect is smaller at the 12–16 concurrency used here, but not zero), with 2 replicas and 1–3 seeds, and without the paired statistics. Kept for history.

Reproducible via [`benchmarks/kaggle_t4x2_vllm.ipynb`](benchmarks/kaggle_t4x2_vllm.ipynb). Two live `vLLM` replicas (`Qwen/Qwen2.5-3B-Instruct`, `--enable-prefix-caching`, `--num-gpu-blocks-override 1500` ≈ 24k KV tokens ≈ 10 prompts/replica, `--max-model-len 4096`), pinned **1 replica per physical NVIDIA T4 GPU** (`CUDA_VISIBLE_DEVICES=0` and `1`), evaluated across **48 distinct ~2.4k-token shared system prompts** to force genuine LRU eviction (`-kv-threshold 0.90`, `-bounded-load 1.25`).

All Scenario A/B and concurrency-sweep numbers below come from **one headless Kaggle session at commit [`54283c3`](https://github.com/dasuzuki1/kvrouter/commit/54283c3)** (includes the [`cf0fad7`](https://github.com/dasuzuki1/kvrouter/commit/cf0fad7) fair least-loaded tie-breaking fix). Raw results: [`benchmarks/results/scenarios_ab_t4x2.json`](benchmarks/results/scenarios_ab_t4x2.json), [`benchmarks/results/concurrency_sweep_t4x2.json`](benchmarks/results/concurrency_sweep_t4x2.json).

#### Scenario B — 70% Hot-Prefix Burst (`concurrency = 16`, `240 reqs/policy`, `seed = 42`)
70% of concurrent traffic targets a single hot system prompt while the remaining 30% follows Zipf (`s = 1.1`) across 48 prefixes:

| Policy | vLLM KV Hit % | Pred. Accuracy | P50 TTFT | P95 TTFT | P99 TTFT | Throughput (req/s) | Errors | Spillovers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `least-connections` | 82.5% | — | 1437.9ms | 3051.3ms | **4237.3ms** | 4.83 | 0 | 0 |
| `round-robin` | 82.9% | — | **324.0ms** | 3077.7ms | 5180.9ms | 4.68 | 0 | 0 |
| `prefix-only` | **87.0%** | 99.2% (-0.8 pp) | 405.5ms | 3240.9ms | 5974.9ms | 4.59 | 0 | 0 |
| **`prefix+load`** | 86.1% | **99.7%** (-0.3 pp) | 367.0ms | **2901.5ms** | 4288.7ms | **5.62** | **0** | **4** |

- **Spillover thesis on real GPUs:** `prefix+load` delivers the lowest **P95 TTFT (`2901.5ms`)** — **-10.5% vs. `prefix-only`**, **-4.9% vs. `least-connections`**, **-5.7% vs. `round-robin`** — and the highest throughput (**`5.62 req/s`**: **+22.4% vs. `prefix-only`**, **+16.4% vs. `least-connections`**, **+20.1% vs. `round-robin`**) with `0` errors across `4` bounded-load spillovers.
- **Tail protection vs. pure prefix affinity:** P99 TTFT drops **-28.2%** (`5974.9ms → 4288.7ms`) while keeping KV hit rate within `0.9 pp` of `prefix-only` (`86.1%` vs. `87.0%`, vs. `82.5–82.9%` for KV-blind policies). `least-connections` keeps a marginally lower P99 (`4237.3ms`, -1.2%).
- **Router KV prediction accuracy:** `kvrouter`'s byte-chunk prefix predictor tracked vLLM's actual block-level prefix-cache hit counter within **0.1–0.8 pp** across both scenarios (**99.2–99.9% accuracy**; `—` for KV-blind policies that do not run prefix prediction).

#### Scenario A — Eviction-Heavy Shared-Prefix RAG (`Zipf s = 1.1`, `concurrency = 12`, `240 reqs/policy`, `seed = 42`)

| Policy | vLLM KV Hit % | Pred. Accuracy | P50 TTFT | P95 TTFT | P99 TTFT | Throughput (req/s) | Errors | Spillovers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `least-connections` | 71.4% | — | 1420.4ms | 3829.6ms | 5843.8ms | 3.52 | 0 | 0 |
| `round-robin` | 73.5% | — | 578.1ms | **2947.1ms** | **5727.1ms** | 3.33 | 0 | 0 |
| `prefix-only` | **80.5%** | **99.9%** (-0.1 pp) | 315.6ms | 3833.7ms | 8160.3ms | 3.35 | 0 | 0 |
| **`prefix+load`** | 75.1% | **99.9%** (-0.1 pp) | **287.2ms** | 4294.7ms | 6805.3ms | **3.65** | **0** | **18** |

- Under genuine KV eviction (`48` prefixes > `20`-prompt aggregate cache), prefix-aware routing raises vLLM's real KV hit rate by **+3.7 to +9.1 pp** over `least-connections` (`71.4% → 75.1–80.5%`) with **99.9%** router prediction accuracy.
- `prefix+load` posts the best **P50 TTFT** (`287.2ms`, **-79.8% vs. `least-connections`**) and highest throughput (`3.65 req/s`, **+3.7% vs. `least-connections`**, **+9.6% vs. `round-robin`**), and cuts `prefix-only`'s P99 by **-16.6%**. It does **not** win P95 here: `round-robin` has the lowest P95 (`2947.1ms`) and `prefix+load` the highest (`4294.7ms`), the cost of cold-prefix spillovers under heavy eviction.

#### Real-GPU 3-Seed Concurrency Sweep (2× Isolated NVIDIA T4, `Qwen2.5-3B-Instruct`)
`64` streaming requests/run × `3` seeds (`1, 2, 3`) on Scenario A (`48` prefixes, `Zipf s = 1.1`), P95 TTFT mean `[min–max]` in ms:

| Concurrency | `least-connections` | `round-robin` | `prefix-only` | **`prefix+load`** |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 2804.2 `[2643.5–2940.5]` | **1834.6** `[1777.9–1895.1]` | 2867.8 `[2823.6–2932.8]` | 2932.6 `[2873.5–2992.2]` |
| 8 | 4102.4 `[3645.2–4385.3]` | 3950.1 `[3895.5–4009.6]` | 5210.2 `[4021.6–5855.3]` | **3734.3** `[3277.8–3975.6]` |
| 12 | 6041.5 `[5574.2–6664.9]` | 5757.4 `[5423.0–5981.4]` | **5125.2** `[4244.9–5860.2]` | 5803.0 `[4482.1–7343.2]` |
| 16 | **7475.1** `[6744.8–8813.0]` | 7506.9 `[6854.2–8726.6]` | 7582.0 `[5868.9–8803.1]` | 8157.3 `[7301.8–8768.4]` |

| Concurrency | KV Hit % (LC / RR / prefix-only / **prefix+load**) | Throughput req/s (LC / RR / prefix-only / **prefix+load**) |
| ---: | ---: | ---: |
| 4 | 46.5 / 47.1 / 60.4 / **57.8** | 1.51 / 1.65 / 1.62 / **1.60** |
| 8 | 47.6 / 46.0 / 60.4 / **52.2** | 1.94 / 1.95 / 2.03 / **2.08** |
| 12 | 47.0 / 46.5 / 60.4 / **53.7** | 2.11 / 2.04 / 2.48 / **2.36** |
| 16 | 46.0 / 45.5 / 60.4 / **55.2** | 2.18 / 2.01 / 2.35 / **2.48** |

- With only `64` requests/run, seed-to-seed spread is large and the P95 min–max ranges overlap heavily at `concurrency ≥ 12`, so **no policy separates cleanly on P95** in this eviction-heavy sweep. `prefix+load` has the lowest mean P95 at `concurrency = 8` (**-9.0% vs. `least-connections`**, **-5.5% vs. `round-robin`**, **-28.3% vs. `prefix-only`**) but the highest at `concurrency = 16`.
- The consistent signals are cache locality and throughput: prefix-aware policies hold **52–60% KV hit rate vs. 45–48%** for KV-blind policies at every concurrency, and `prefix+load` has the highest throughput at `concurrency = 16` (`2.48 req/s`, **+13.8% vs. `least-connections`**, **+23.4% vs. `round-robin`**).

![P95 TTFT vs. Concurrency on 2x Isolated NVIDIA T4](benchmarks/results/p95_ttft_vs_concurrency_t4x2.png)

#### Real-GPU 3×3 Threshold Sensitivity Sweep (`prefix+load`, Scenario B, 2× T4)
*(From an earlier Kaggle session; not re-run in the `54283c3` session above.)*

`192` streaming requests/cell, `concurrency = 16`, `seed = 42` across `kvThreshold ∈ {0.80, 0.90, 0.95}` × `boundedLoad ∈ {1.25, 1.50, 1.80}`:

| KV Threshold | Bounded Load | vLLM KV Hit % | Pred. Accuracy | P95 TTFT | Throughput (req/s) | Errors | Spillovers |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.80 | 1.25 | 83.9% | 99.9% | **3108.8ms** | **5.18** | 0 | 8 |
| 0.80 | 1.50 | 84.0% | 98.3% | 3611.7ms | 4.88 | 0 | 7 |
| 0.80 | 1.80 | 85.0% | 99.3% | 4599.5ms | 4.41 | 0 | 1 |
| 0.90 | 1.25 | 83.4% | 98.9% | 4379.4ms | 4.95 | 0 | 10 |
| 0.90 | 1.50 | 84.5% | 99.3% | 3593.9ms | 5.03 | 0 | 5 |
| 0.90 | 1.80 | 85.0% | 96.7% | 4143.5ms | 4.72 | 0 | 2 |
| 0.95 | 1.25 | 83.9% | 99.0% | 3778.6ms | 4.90 | 0 | 10 |
| 0.95 | 1.50 | 83.4% | 95.8% | 4977.7ms | 4.50 | 0 | 8 |
| 0.95 | 1.80 | 85.0% | 99.9% | 3167.5ms | 5.03 | 0 | 1 |

- Across all 9 threshold combinations on real GPUs: **`0` errors**, **83.4–85.0% vLLM KV hit rate**, **95.8–99.9% prediction accuracy**, and tighter `boundedLoad` (`1.25–1.50`) consistently triggers `5–10` spillovers to keep throughput near `4.9–5.2 req/s`.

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

# Or deploy via Helm + KEDA, with the same EndpointSlice discovery:
helm upgrade --install kvrouter ./deploy/helm/kvrouter \
  --namespace inference --create-namespace \
  --set discovery.mode=k8s \
  --set discovery.service=vllm-inference \
  --set keda.scaleTargetRef.name=vllm-inference
```

`make e2e-kind` runs the whole stack on a local kind cluster without a GPU. It uses `mockvllm` pods as the backend Deployment, a minimal Prometheus Operator, and KEDA. It applies load, lowers it, then goes idle, and checks three things: KEDA scaled the backends out and back in, kvrouter's backend set tracked the ready pods through EndpointSlices, and no requests failed while pods were drained.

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
│   ├── kaggle_t4x2_vllm.ipynb # Real-GPU 2x vLLM on 2x T4 (Kaggle) eviction, burst & sweep notebook
│   └── results/               # 4x L4 paired results (l4x4/) + earlier 2x T4 Kaggle JSONs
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
│   ├── paired_bench.py # Paired, per-request-logged live vLLM benchmark (aiohttp client)
│   ├── modal_bench.py  # Modal runner: one 4x L4 container per seed
│   ├── analyze_bench.py # Seed-level paired t-test / sign-flip / Holm analysis
│   ├── demo_llama.sh   # Local multi-replica llama-server + kvrouter demo script
│   ├── ollama_shim.py  # Lightweight Prometheus /metrics shim for bare ollama backends
│   └── verify_formal.py # Z3 SMT formal proofs for 5 routing & prefix-store invariants
├── deploy/helm/kvrouter/  # Helm chart (Deployment, Service, ServiceMonitor, KEDA ScaledObject)
└── Makefile
```
