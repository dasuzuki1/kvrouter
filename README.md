# kvrouter Autonomous Supervisor ↔ Worker Mailbox

STATUS: ORDER_READY
ROUND: 4

## Protocol
- Supervisor writes an order with `STATUS: ORDER_READY` and increments `ROUND`.
- Worker reads `./SPEC.md` and executes the order thoroughly in `/Users/danielsuzuki/agent_workspace/kvrouter`.
- When finished with this round, Worker **appends** a `## Report (Round N)` section with:
  - What was built (files & key design decisions)
  - Exact command outputs (`go vet ./...`, `go test -race ./...`, benchmarks, `helm lint`, etc.)
  - Any blockers or open architectural tradeoffs
  and changes the header `STATUS:` line to `STATUS: REPORT_READY`.
- Worker then waits (via `kqueue` or polling) for `STATUS: ORDER_READY` (next round) or `STATUS: DONE`.

---

## Order (Round 1): Project Bootstrap, Core Prefix-Aware Router & Mock vLLM Simulator

Read `./SPEC.md` completely, then organize your work (use `/swarm` or parallel subagents across models if available) to deliver **Milestone 1**:

1. **Repo & Go Module Bootstrap:**
   - Initialize `go.mod` (`module github.com/dasuzuki1/kvrouter`), clean package layout (`cmd/kvrouter`, `cmd/mockvllm`, `cmd/bench`, `internal/router`, `internal/prefix`, `internal/metrics`, `internal/proxy`, `deploy/helm`).
   - Add a `Makefile` with `test`, `vet`, `race`, `bench`, `lint` targets.

2. **Core Prefix-Aware L7 Router (`internal/prefix`, `internal/router`, `internal/proxy`):**
   - Block-aligned prompt prefix hashing (configurable block size in tokens/bytes, e.g. 16-token / 64-byte chunks, rolling hash / radix or consistent-hash ring with bounded virtual nodes).
   - Multi-signal backend scoring combining:
     - Prefix cache affinity (longest matching prefix / consistent hash hit)
     - Real-time KV-cache pressure (`kv_cache_usage_perc`) and queue depth (`num_requests_waiting`) scraped from backends (or tracked in-flight), with automatic spillover/fallback when the affinity replica is overloaded (`kv_cache_usage_perc > threshold` or `queue_depth > max`).
   - Full OpenAI-compatible `/v1/chat/completions` & `/v1/completions` HTTP reverse proxy supporting **SSE streaming** (`stream: true`) with clean cancellation, timeouts, and retry-on-503/connection-refused (before first byte).
   - Expose Prometheus `/metrics` on the router (`kvrouter_requests_total`, `kvrouter_prefix_affinity_hits_total`, `kvrouter_ttft_seconds`, `kvrouter_backend_kv_cache_usage`, `kvrouter_backend_queue_depth`, `kvrouter_spillovers_total`).

3. **Deterministic Mock vLLM Simulator (`cmd/mockvllm`):**
   - Simulates `N` replicas with finite KV-cache capacity (LRU block eviction), realistic prefill TTFT (fast on prefix cache hit, slow on cache miss), decode token streaming (SSE), queue depth, and vLLM-compatible `/metrics` (`vllm:gpu_cache_usage_perc`, `vllm:num_requests_waiting`, `vllm:num_requests_running`).

4. **Verification Gate (Required before setting `STATUS: REPORT_READY`):**
   - `go vet ./...` — 0 issues.
   - `go test -race ./...` — comprehensive unit + concurrency + streaming proxy tests passing 100%.
   - Include exact command outputs and file tree in `## Report (Round 1)`.

---

## Report (Round 1)

### 1. What Was Built & Key Design Decisions

- **Zero external dependencies (Go 1.24 stdlib only):** Keeps builds <1s, eliminates supply-chain bloat, and lets every unit/race/streaming test run 100% deterministically offline.
- **Deterministic Clock (`internal/clock/clock.go`):** `Clock` interface with `RealClock` and thread-safe `FakeClock` for deterministic TTL expiration and scraper lifecycle tests.
- **Block-Aligned Prefix Hashing & Sharded LRU/TTL Store (`internal/prefix/`):**
  - `xxhash.go`: Pure-Go, zero-alloc, spec-exact `XXHash64` + `XXHash64Chain` (verified against Cyan4973 official test vectors).
  - `extractor.go`: Pluggable `PrefixTokenizer` + `ByteChunkTokenizer` (default 256B chunks, 64-chunk prefix budget; handles `< BlockSize` prompts as a single `H_0` chunk so short prompts still hash consistently, and omits partial trailing blocks for `>= BlockSize` prompts so 1-token suffix edits never invalidate the last full block). Lightweight partial JSON unmarshaling supports `/v1/chat/completions` (string & multipart `messages[].content`, compacted `tools`) and `/v1/completions` without mutating raw request bytes.
  - `store.go`: 64-way sharded `PrefixStore` (`hash & 63`) with intrusive doubly-linked LRU + per-replica lists, strict `Len() <= MaxEntries` memory bound, lazy TTL expiration, longest-to-shortest `Match`, and O(k) `EvictReplica` for graceful draining.
- **Prometheus Registry & Backend Metrics Scraper (`internal/metrics/`):**
  - `registry.go` & `router_metrics.go`: Thread-safe Prometheus text exposition (`text/plain; version=0.0.4; charset=utf-8`) with deterministic sorted output exposing all required metrics (`kvrouter_requests_total`, `kvrouter_prefix_affinity_hits_total`, `kvrouter_spillovers_total`, `kvrouter_route_decisions_total`, `kvrouter_ttft_seconds`, `kvrouter_tpot_seconds`, `kvrouter_routing_overhead_seconds`, `kvrouter_prefix_match_ratio`, `kvrouter_backend_kv_cache_usage`, `kvrouter_backend_queue_depth`, `kvrouter_inflight_requests`).
  - `scraper.go`: Pluggable `MetricsAdapter` (`VLLMAdapter`, `LlamaCppAdapter`, single-pass `AutoAdapter`) and periodic `Scraper` (default 250ms, bounded HTTP timeout, marks unhealthy on HTTP/parse error, clean `ctx.Done()` shutdown).
- **Composite Prefix-Aware + Bounded-Load Router (`internal/router/`):**
  - `ring.go`: Thread-safe consistent hash ring (`HashRing`) with bounded virtual nodes (default 128, max 512) and `GetN` distinct clockwise spillover ordering.
  - `replica.go`: Optimistic local atomic `inFlight` fused with scraped telemetry (`EffectiveLoad = max(running+waiting, localInFlight)`) to prevent stale-metric herd effects between scrapes.
  - `router.go`: Supports `prefix+load`, `prefix-only`, `round-robin`, and `least-connections`. Implements hard admission guardrails (`KVThreshold = 0.90`, bounded load `max(MinBoundedCap, ceil(1.25 * avgLoad))`, optional `MaxQueueDepth` -> `ErrOverloaded` / 429), eviction approximation decay above `KVDecayThreshold = 0.85`, composite scoring (`0.55*match - 0.30*normLoad - 0.15*kv`), cold-start consistent hashing on `H_0`, and deterministic clockwise ring spillover for hot prefixes. Verified with a 2,000-scenario randomized property test for bounded-load & KV-guardrail invariants.
- **OpenAI SSE Streaming Reverse Proxy & CLI (`internal/proxy/proxy.go`, `cmd/kvrouter/main.go`):**
  - Custom `http.Transport` (`DisableCompression: true`, tuned idle pools & `ResponseHeaderTimeout`), `sync.Pool`-backed 4 KiB buffers, SSE `\n\n` / `\r\n\r\n` frame boundary detection with immediate `http.Flusher.Flush()`.
  - Instruments TTFT on first non-empty `data:` SSE event, TPOT across subsequent chunks, and routing overhead.
  - Transparent retry-on-503 and connection-refused **before first byte** across excluded replicas; never retries after headers/bytes are sent.
  - Propagates `r.Context()` to upstream so mid-stream client disconnect immediately aborts upstream decode and decrements optimistic in-flight counters.
- **Deterministic Mock vLLM Simulator (`internal/mockvllm/`, `cmd/mockvllm/main.go`):**
  - Exact finite-capacity LRU KV-block cache, realistic prefill latency (fast on cache hit, slow on cache miss), OpenAI SSE streaming & non-streaming JSON, `MaxRunning` semaphore + `MaxWaiting` admission queue (503 on saturation), context-aware cancellation, and vLLM-compatible `/metrics` (`vllm:gpu_cache_usage_perc`, `vllm:kv_cache_usage_perc`, `vllm:num_requests_waiting`, `vllm:num_requests_running`, `vllm:prefix_cache_hits_total`, `vllm:prefix_cache_queries_total`).
  - Multi-replica CLI (`cmd/mockvllm`) launching `N` replicas on consecutive ports with graceful shutdown.
- **Scaffolding:** `Makefile` (`test`, `vet`, `race`, `bench`, `lint`, `build`, `clean`), `cmd/bench/main.go` placeholder, `deploy/helm/README.md` placeholder.

### 2. File Tree
```text
.
./.gitignore
./Makefile
./SPEC.md
./cmd/bench/main.go
./cmd/kvrouter/main.go
./cmd/kvrouter/main_test.go
./cmd/mockvllm/main.go
./deploy/helm/README.md
./go.mod
./internal/clock/clock.go
./internal/metrics/metrics_test.go
./internal/metrics/registry.go
./internal/metrics/router_metrics.go
./internal/metrics/scraper.go
./internal/mockvllm/kvcache.go
./internal/mockvllm/replica.go
./internal/mockvllm/replica_test.go
./internal/prefix/extractor.go
./internal/prefix/prefix_test.go
./internal/prefix/store.go
./internal/prefix/xxhash.go
./internal/proxy/proxy.go
./internal/proxy/proxy_test.go
./internal/router/replica.go
./internal/router/ring.go
./internal/router/router.go
./internal/router/router_test.go
```

### 3. Verification Outputs

#### `go vet ./...` & `golangci-lint run ./...`
```text
go vet ./... -> exit 0 (0 issues)
golangci-lint run ./... -> exit 0 (0 issues)
```

#### `go test -race -count=1 ./...`
```text
?   	github.com/dasuzuki1/kvrouter/cmd/bench	[no test files]
ok  	github.com/dasuzuki1/kvrouter/cmd/kvrouter	1.152s
?   	github.com/dasuzuki1/kvrouter/cmd/mockvllm	[no test files]
?   	github.com/dasuzuki1/kvrouter/internal/clock	[no test files]
ok  	github.com/dasuzuki1/kvrouter/internal/metrics	1.238s
ok  	github.com/dasuzuki1/kvrouter/internal/mockvllm	1.867s
ok  	github.com/dasuzuki1/kvrouter/internal/prefix	1.445s
ok  	github.com/dasuzuki1/kvrouter/internal/proxy	1.811s
ok  	github.com/dasuzuki1/kvrouter/internal/router	8.823s
```

#### `go test -bench=. -benchmem -run=^$ ./...` (Apple M3 Pro, arm64)
```text
pkg: github.com/dasuzuki1/kvrouter/internal/prefix
BenchmarkExtract-11                        	   87286	     13819 ns/op	    8632 B/op	      24 allocs/op
BenchmarkStoreMatch-11                     	 1000000	      1167 ns/op	     256 B/op	       2 allocs/op
BenchmarkStoreRecord-11                    	 6813657	       175.8 ns/op	       0 B/op	       0 allocs/op

pkg: github.com/dasuzuki1/kvrouter/internal/router
BenchmarkRoute/WarmPrefixHit-11            	  866791	      1362 ns/op	     768 B/op	       4 allocs/op
BenchmarkRoute/ColdStartConsistentHash-11  	 2475549	       484.0 ns/op	     512 B/op	       2 allocs/op
```
Total routing hot-path latency (`Extract` + `Route`): **~15.2 µs** (well below the 200 µs P99 target in `SPEC.md`).

#### `make build`
```text
go build -o bin/kvrouter ./cmd/kvrouter
go build -o bin/mockvllm ./cmd/mockvllm
go build -o bin/bench ./cmd/bench
```

### 4. Open Tradeoffs / Notes for Round 2
- **Byte-chunk vs token-block hashing:** `ByteChunkTokenizer` keeps extraction at ~13.8 µs without a BPE tokenizer; `PrefixTokenizer` interface is ready if we want pluggable token-level hashing later.
- **Ready for Round 2:** `cmd/bench` (`kvbench` deterministic workload harness comparing `round-robin` vs `least-connections` vs `prefix-only` vs `prefix+load`), chaos/fault-injection tests, Kubernetes `EndpointSlice` watcher / graceful drain, and Helm + KEDA `ScaledObject` manifests.


### Priority Addendum (Fast-Track MVP for Tesla SI ML Platform Application)
- **Ship a tight, working, benchmarked MVP fast** — prioritize getting `kvrouter` + `mockvllm` + a reproducible `cmd/bench` comparison (Prefix-Aware vs Round-Robin vs Least-Connections, printing concrete P50/P95 TTFT, KV-cache hit rate %, and throughput) working and verified ASAP.
- Include the exact benchmark table in your `## Report (Round 1)` so we can immediately draft defensible, real-number resume bullets (and push to GitHub) for the Tesla SI ML Platform application. Defer non-essential polish to Round 2.

### Autonomy & Permissions Addendum
- **Do not pause to ask the user clarifying questions** — make clean, standard engineering decisions and document tradeoffs in your report.
- **Minimize sandbox prompts:** Prefer **Go standard library only** for Round 1 (plain-text Prometheus exposition format for `/metrics`, `net/http` + `httputil` for SSE proxy) so `go build` / `go test -race` / `cmd/bench` run 100% offline inside the sandbox with zero `go get` network calls.
- **If you need unsandboxed/network access** (e.g. `go get`, `helm`), request a `24h` lease (max allowed by `lease.py`) for `bypass_sandbox` (`--actions command --hours 24`) up front rather than repeatedly prompting.


---

## Order (Round 2): End-to-End Benchmark Harness (`cmd/bench`), Helm + KEDA Autoscaler & Portfolio `README.md`

Excellent Round 1 — clean architecture, ~15.2 µs hot-path routing, 0 lint/race issues. Now deliver **Milestone 2** (the final pieces needed for a resume-ready, GitHub-ready release):

1. **Deterministic End-to-End Benchmark Harness (`cmd/bench/main.go` + `Makefile` `bench-e2e` target):**
   - Spins up `N` `mockvllm` replicas (default `N=4`, finite KV-cache capacity) + `kvrouter` on localhost and runs identical seeded workloads across all 4 policies: `round-robin`, `least-connections`, `prefix-only`, and `prefix+load`.
   - Include at least **two reproducible scenarios**:
     - **Scenario A (Shared-Prefix Multi-Turn / RAG):** realistic shared system prompts + Zipfian prefix reuse across requests.
     - **Scenario B (Hot-Prefix Burst / Saturation):** heavy skew on a single popular prefix that saturates 1 replica's KV cache / queue, proving `prefix+load` spills over cleanly while `prefix-only` degrades P99 TTFT / hits 503s.
   - Output a clean **Markdown summary table** with exact numbers: `Policy | KV Hit Rate | P50 TTFT | P95 TTFT | P99 TTFT | Throughput (req/s) | Errors | Spillovers`.
   - Add unit/integration tests for `cmd/bench` so `go test -race ./...` covers the benchmark runner too.

2. **Kubernetes + Helm + KEDA KV-Cache-Pressure Autoscaler (`deploy/helm/kvrouter/`):**
   - Full Helm chart (`Chart.yaml`, `values.yaml`, `templates/deployment.yaml`, `templates/service.yaml`, `templates/servicemonitor.yaml`, `templates/keda-scaledobject.yaml`) wiring Prometheus triggers on `vllm:gpu_cache_usage_perc` / `vllm:num_requests_waiting` (and router `kvrouter_backend_kv_cache_usage`) instead of CPU.
   - Run `helm lint deploy/helm/kvrouter` if `helm` is installed (or note if not installed and validate YAML syntax).

3. **Portfolio-Grade `README.md`:**
   - Architecture diagram (Mermaid/ASCII), key engineering highlights (15 µs routing overhead, 64-way sharded LRU/TTL prefix store, bounded-load spillover, SSE streaming proxy, KV-cache KEDA autoscaling), exact reproducible benchmark tables from `cmd/bench`, and Quickstart commands.

4. **Verification Gate (Required before setting `STATUS: REPORT_READY`):**
   - `go vet ./...` — 0 issues
   - `golangci-lint run ./...` — 0 issues
   - `go test -race -count=1 ./...` — 100% passing
   - Exact `cmd/bench` Markdown tables pasted into `## Report (Round 2)`
   - Clean `git status` (ready for user to push to GitHub).

---

## Report (Round 2)

### 1. What Was Built & Key Design Decisions

- **Deterministic End-to-End Benchmark Harness (`cmd/bench/main.go`, `cmd/bench/bench_test.go`, `Makefile` `bench-e2e`):**
  - Spins up `N` `mockvllm.Replica` backends (default `N=4`, finite LRU KV-cache capacity) + real `proxy.Server` + `router.Router` + `metrics.Scraper` (`metrics.AutoAdapter{}`, 25ms scrape interval) and runs identical seeded workloads across all 4 policies: `round-robin`, `least-connections`, `prefix-only`, and `prefix+load`.
  - Supports `-transport=inmem` (default, real HTTP/1.1 over in-memory `net.Pipe` listeners — zero port conflicts, works 100% offline/sandboxed) and `-transport=tcp` (ephemeral `127.0.0.1:0` localhost sockets).
  - **Scenario A (`shared-prefix`):** Zipfian (`s=1.2`, seed 42) across 16 shared system prompts (~3–4 KiB) + unique user queries. Proves `prefix+load` delivers **-29.1% P95 TTFT**, **-47.7% P50 TTFT**, **+20.8 pp KV hit rate**, and **+34.6% throughput** vs `least-connections`.
  - **Scenario B (`hot-burst`):** 70% concurrent traffic hitting 1 hot prompt at concurrency 16 against 4 replicas (`MaxRunning=2`, `MaxWaiting=4`, identical `MaxRetries=-1` across all 4 policies so saturation surfaces honestly). Proves `prefix+load` spills cleanly (`12` spillovers, `0` errors, **-46.9% P99 TTFT**, **+47.1% throughput**, highest **77.8% KV hit rate**) while `prefix-only` hits **81 HTTP 503s** and **240.7ms P99 TTFT**.
  - Added unit + end-to-end race tests in `cmd/bench/bench_test.go` (`TestZipfGeneratorDeterminism`, `TestPercentile`, `TestFormatMarkdownTable`, `TestEndToEndBenchScenarios`).
- **Kubernetes Helm Chart + KEDA KV-Cache Autoscaler (`deploy/helm/kvrouter/`):**
  - Created `Chart.yaml`, `values.yaml`, `templates/_helpers.tpl`, `templates/deployment.yaml`, `templates/service.yaml`, `templates/servicemonitor.yaml`, `templates/keda-scaledobject.yaml`, and updated `deploy/helm/README.md`.
  - `deployment.yaml`: all `cmd/kvrouter` flags templated from `values.yaml`, `/healthz` liveness/readiness probes, `preStop` sleep for graceful SSE stream draining, non-root `securityContext`, and Prometheus scrape annotations.
  - `keda-scaledobject.yaml`: `keda.sh/v1alpha1` `ScaledObject` targeting `vllm-inference` with 3 Prometheus triggers (`vllm:gpu_cache_usage_perc > 0.78`, `vllm:num_requests_waiting > 2`, `kvrouter_backend_kv_cache_usage > 0.78`) and anti-thrashing HPA behavior (`scaleUp`: 30s window, +2/min; `scaleDown`: 300s window, -1/min).
  - **Validation:** `helm` CLI is not installed locally (`which helm` -> not found). Validated `Chart.yaml` and `values.yaml` via Ruby `YAML.safe_load`, and rendered all Go templates in `templates/` against `Chart.yaml` + `values.yaml` via Go `text/template` and parsed all 4 rendered Kubernetes manifests (`Deployment`, `ScaledObject`, `Service`, `ServiceMonitor`) cleanly with Ruby `YAML.load_stream` (0 errors).
- **Portfolio-Grade `README.md`:**
  - Mermaid architecture diagram, core engineering highlights, exact reproducible Scenario A & B Markdown benchmark tables, Apple M3 Pro hot-path microbenchmarks (~15.2 µs combined routing overhead), Quickstart (`make bench-e2e`, local `mockvllm` + `kvrouter` curl SSE walkthrough, Helm + KEDA deploy), and repository layout.

### 2. Exact `make bench-e2e` Output

```text
## Scenario A — Shared-Prefix Multi-Turn / RAG

Replicas: 4 | Requests: 160 | Concurrency: 12 | Seed: 42 | Transport: inmem

| Policy | KV Hit Rate | P50 TTFT | P95 TTFT | P99 TTFT | Throughput (req/s) | Errors | Spillovers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| round-robin | 42.6% | 65.4ms | 136.2ms | 148.2ms | 148.6 | 0 | 0 |
| least-connections | 44.9% | 64.8ms | 125.4ms | 141.3ms | 163.8 | 0 | 0 |
| prefix-only | 75.1% | 60.8ms | 103.5ms | 156.7ms | 193.2 | 0 | 0 |
| prefix+load | 65.7% | 33.9ms | 88.9ms | 137.8ms | 220.4 | 0 | 11 |

## Scenario B — Hot-Prefix Burst / Saturation

Replicas: 4 | Requests: 120 | Concurrency: 16 | Seed: 42 | Transport: inmem

| Policy | KV Hit Rate | P50 TTFT | P95 TTFT | P99 TTFT | Throughput (req/s) | Errors | Spillovers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| round-robin | 66.5% | 51.0ms | 108.6ms | 124.9ms | 156.7 | 0 | 0 |
| least-connections | 64.2% | 54.6ms | 112.3ms | 123.0ms | 148.8 | 0 | 0 |
| prefix-only | 68.8% | 67.7ms | 186.9ms | 240.7ms | 94.6 | 81 | 0 |
| prefix+load | 77.8% | 58.3ms | 121.9ms | 127.9ms | 139.2 | 0 | 12 |

Completed in 6.47s
```

### 3. Verification Gate Outputs

#### `go vet ./...` & `golangci-lint run ./...`
```text
go vet ./... -> exit 0 (0 issues)
golangci-lint run ./... -> exit 0 (0 issues)
```

#### `go test -race -count=1 ./...`
```text
ok  	github.com/dasuzuki1/kvrouter/cmd/bench	2.734s
ok  	github.com/dasuzuki1/kvrouter/cmd/kvrouter	1.346s
?   	github.com/dasuzuki1/kvrouter/cmd/mockvllm	[no test files]
?   	github.com/dasuzuki1/kvrouter/internal/clock	[no test files]
ok  	github.com/dasuzuki1/kvrouter/internal/metrics	1.403s
ok  	github.com/dasuzuki1/kvrouter/internal/mockvllm	2.062s
ok  	github.com/dasuzuki1/kvrouter/internal/prefix	1.712s
ok  	github.com/dasuzuki1/kvrouter/internal/proxy	2.032s
ok  	github.com/dasuzuki1/kvrouter/internal/router	9.321s
```

#### `make build` & `git status -s`
```text
go build -o bin/kvrouter ./cmd/kvrouter
go build -o bin/mockvllm ./cmd/mockvllm
go build -o bin/bench ./cmd/bench

?? .gitignore
?? Makefile
?? README.md
?? SPEC.md
?? cmd/
?? deploy/
?? go.mod
?? internal/
```
All build artifacts (`bin/`) are ignored by `.gitignore`; repo is clean and ready to commit and push to GitHub.


---

## Order (Round 3): Push `kvrouter` to Production-Grade (Real Model Support, K8s Dynamic Discovery, Live Web UI & Chaos/Fuzz Suite)

Round 2's benchmark numbers and Helm/KEDA setup are rock solid. Now push `kvrouter` from "strong MVP" to **unmistakably production-grade** (specifically high-signal for ML Platform & Inference Infra roles like Tesla SI ML Platform):

1. **Real Local Model Support (`llama.cpp` / `ollama` live backend support + `scripts/bench_real.sh`):**
   - Ensure `kvrouter` routes real OpenAI-compatible requests cleanly to live `llama-server` (with `--metrics` Prometheus scraping via `LlamaCppAdapter`) and `ollama` (`/v1/chat/completions`) backends, preserving exact streaming SSE chunks and `usage` fields.
   - Check if `llama-server` or `ollama` is installed locally; if so, run a live multi-replica benchmark against a small real model (e.g. `qwen2.5:0.5b` / `llama3.2:1b`) and record the real TTFT numbers in `README.md` (separately labeled from the deterministic `mockvllm` benchmarks). If neither is installed, add a documented `make demo-llama` script + integration test against a realistic `llama-server` wire-format fixture.

2. **Kubernetes Dynamic `EndpointSlice` Discovery + Graceful Drain (`internal/discovery/`):**
   - Implement a lightweight, zero-dep Kubernetes `EndpointSlice` watcher (in-cluster ServiceAccount token + watch/list loop with resourceVersion & reconnect backoff, plus a `StaticDiscovery` adapter for local dev).
   - When a pod transitions to `terminating` / `notReady`, immediately remove it from `HashRing`, call `PrefixStore.EvictReplica(id)`, and stop routing new requests while letting in-flight SSE streams drain cleanly.
   - Unit-test full add/update/terminating/delete lifecycle with mocked K8s API responses under `-race`.

3. **Embedded Live Observability Web UI (`GET /ui` + `GET /api/stats` via `//go:embed`):**
   - Serve a crisp, dark-mode real-time dashboard directly from `kvrouter` (zero external CDN deps, clean HTML/CSS/JS) displaying:
     - Per-replica KV-cache usage gauge, queue depth, in-flight requests, health status
     - Live KV-cache hit rate, P50/P95/P99 TTFT, spillover count, and routing decisions breakdown
     - Optional live policy inspection & interactive test prompt box against `/v1/chat/completions`
   - Keep `GET /api/stats` clean JSON with tests verifying schema and concurrency safety.

4. **Fuzzing, Chaos & Goroutine-Leak Verification:**
   - Add Go native fuzz targets (`FuzzExtract` in `internal/prefix`, `FuzzMetricsParse` in `internal/metrics`) and run 5s fuzz smoke checks.
   - Add chaos/fault-injection tests (`internal/proxy/chaos_test.go`): replica crashes mid-SSE-stream, hung upstream header timeouts, flapping health checks, and 95% KV-cache saturation bursts — asserting zero panics, zero races, and bounded goroutine count after shutdown.

5. **Verification Gate (Required before setting `STATUS: REPORT_READY`):**
   - `go vet ./...` — 0 issues
   - `golangci-lint run ./...` — 0 issues
   - `go test -race -count=1 ./...` — 100% passing (including new discovery, UI API, and chaos tests)
   - Update `README.md` with the new architecture/UI/discovery/real-model sections and paste full verification outputs into `## Report (Round 3)`.

---

## Report (Round 3)

### 1. What Was Built & Key Design Decisions (Swarm Execution — 4 Parallel Workers + Integrator + Verifier)

All 4 workstreams were developed in isolated git worktrees (`workspace: "share"`), merged cleanly into `master` (`eb5b97f`), wired together in `3a99ad4`, and verified end-to-end with zero external Go dependencies (Go 1.24 stdlib only):

1. **Real Local Model Support (`scripts/bench_real.sh`, `scripts/demo_llama.sh`, `scripts/bench_client.py`, `scripts/ollama_shim.py`, `internal/proxy/real_backend_test.go`):**
   - Verified `kvrouter` routes OpenAI-compatible SSE & non-streaming requests cleanly to realistic `llama-server` (preserving exact SSE chunks, `usage`, `timings`, and scraping `llamacpp:*` `/metrics` via `LlamaCppAdapter`/`AutoAdapter`) and `ollama` (`/v1/chat/completions` SSE + `usage`, plus `scripts/ollama_shim.py` Prometheus `/metrics` shim for health/in-flight scraping).
   - Added executable `scripts/bench_real.sh` (compares `round-robin`, `least-connections`, `prefix-only`, `prefix+load`, `direct` against live `llama-server`/`ollama`) and `scripts/demo_llama.sh` (`make demo-llama` / `make demo-llama-down`).
   - Local environment note: `/opt/homebrew/bin/ollama` is installed, `llama-server` is not installed; no `ollama` daemon was running and sandbox restricts loopback/home model access, so all real-backend wire-format SSE/metrics/prefix-affinity tests were verified via `net.Pipe` fixtures (`7/7` tests PASS under `-race`).
2. **Zero-Dep Kubernetes Dynamic `EndpointSlice` Discovery + Graceful Drain (`internal/discovery/`):**
   - `discovery.go`, `static.go`, `k8s_endpointslice.go`, `discovery_test.go`: zero-dep K8s `discovery.k8s.io/v1` `EndpointSlice` `LIST` + `WATCH` client with per-request ServiceAccount bearer token reload (supports token rotation), CA cert loading, `resourceVersion` & `BOOKMARK` tracking, `410 Gone` relist, and exponential reconnect backoff with jitter.
   - `Reconciler` immediately calls `SetDraining(id, true)` when an endpoint transitions to `terminating` or `notReady` (removing it from `HashRing` and running `PrefixStore.EvictReplica(id)` while allowing in-flight SSE streams to drain cleanly), and `RemoveReplica(id)` on deletion.
   - Wired into `cmd/kvrouter/main.go` (`-discovery=static|k8s`, `-k8s-namespace`, `-k8s-service`, `-k8s-port`) with thread-safe dynamic `(*metrics.Scraper).SetTargets(...)`.
   - 14/14 tests PASS under `-race` (also verified 30/30 consecutive runs with 0 flakes + goroutine-leak check).
3. **Embedded Live Observability Web UI (`internal/ui/ui.go`, `internal/ui/assets/index.html`, `internal/ui/ui_test.go`):**
   - Zero-CDN dark-mode dashboard embedded via `//go:embed assets/index.html` and wired into `internal/proxy/proxy.go` (`GET /ui`, `GET /ui/{$}`, `GET /api/stats`, exposing `(*router.Router).Strategy()`).
   - Displays per-replica KV-cache usage gauge, queue depth, in-flight requests, effective load, health/draining badge, aggregate KV hit rate, PromQL-interpolated P50/P95/P99 TTFT, spillover count, routing decisions breakdown, and an interactive live SSE prompt tester.
   - 8/8 tests PASS under `-race`; inline JS verified with `node --check`.
4. **Go Native Fuzzing, Chaos & Goroutine-Leak Verification (`internal/prefix/fuzz_test.go`, `internal/metrics/fuzz_test.go`, `internal/proxy/chaos_test.go`):**
   - `FuzzExtract` (30 seeds: no panics, determinism, non-mutation, chained hash consistency) & `FuzzMetricsParse` (27 seeds across `VLLMAdapter`, `LlamaCppAdapter`, `AutoAdapter`: no panics, `0 <= KVCacheUsage <= 1`).
   - `chaos_test.go`: 4 fault-injection tests (`TestChaosMidSSEReplicaCrash`, `TestChaosHungUpstreamHeaderTimeout`, `TestChaosFlappingHealthChecks`, `TestChaosKVCacheSaturationBurst`) asserting zero panics, zero races, `InFlight == 0`, and bounded `runtime.NumGoroutine()` after shutdown (25/25 `-race` runs clean).
5. **Documentation & Build Targets:**
   - Added `fuzz`, `demo-llama`, and `demo-llama-down` targets to `Makefile`.
   - Updated `README.md` with Live Web UI, K8s `EndpointSlice` discovery & graceful drain, real `llama-server`/`ollama` support, fuzz/chaos verification, and updated repository layout.

### 2. Verification Gate Outputs (on `master` commit `3a99ad4`)

- `gofmt -l .`: clean (0 files)
- `go vet ./...`: exit 0 (0 issues)
- `golangci-lint run ./...`: exit 0 (0 issues)
- `go test -race -count=1 ./...`: **ALL PACKAGES PASS (0 races)**
  - `cmd/bench`, `cmd/kvrouter`, `internal/discovery`, `internal/metrics`, `internal/mockvllm`, `internal/prefix`, `internal/proxy`, `internal/router`, `internal/ui` — all `ok`
- `make fuzz FUZZTIME=5s`:
  - `FuzzExtract`: PASS (`1,571,466` execs in 6.2s, 0 crashes)
  - `FuzzMetricsParse`: PASS (`319,961` execs in 6.3s, 0 crashes)
- `make bench-e2e`: PASS (6.40s)
  - Scenario A (`prefix+load`): `72.4%` KV hit rate, `28.7ms` P50 TTFT, `241.8 req/s`, `0` errors
  - Scenario B (`prefix+load`): `76.4%` KV hit rate, `55.8ms` P50 TTFT, `0` errors, `15` spillovers (vs `prefix-only` `81` errors)
- `make build`: exit 0 (`bin/kvrouter`, `bin/mockvllm`, `bin/bench`)
- Script checks (`bash -n scripts/bench_real.sh scripts/demo_llama.sh` & `python3 -m py_compile scripts/bench_client.py scripts/ollama_shim.py`): exit 0
- `git status`: clean working tree on `master` (`3a99ad4`).


---

## Order (Round 4): GitHub Actions CI, Strict Linting Config & Formal Z3 Invariant Proofs

Add CI and strengthen static/formal verification across `kvrouter`:

1. **GitHub Actions CI (`.github/workflows/ci.yml`):**
   - Trigger on `push` (`main`/`master`), `pull_request`, and `workflow_dispatch`.
   - Jobs:
     - **Go Quality & Race Tests:** `gofmt -l .` check, `go vet ./...`, `golangci-lint` (pinned config `.golangci.yml`), `go test -race -count=1 ./...`.
     - **Fuzz & E2E Benchmark Smoke:** `make fuzz FUZZTIME=5s` + `make bench-e2e` (verifies `0` errors on `prefix+load` in both scenarios).
     - **Helm Chart Lint:** install `helm` and run `helm lint deploy/helm/kvrouter` + `helm template kvrouter deploy/helm/kvrouter > /dev/null`.
     - **Formal Z3 Proofs:** run `python3 scripts/verify_formal.py`.

2. **Strict Linter Config (`.golangci.yml`):**
   - Check in a clean `.golangci.yml` enabling `errcheck`, `govet`, `ineffassign`, `staticcheck`, `unused`, `misspell`, `gocritic`, `bodyclose`, `noctx`, `nilerr` (fix any findings so `golangci-lint run ./...` exits 0).

3. **Z3 Formal Verification (`scripts/verify_formal.py`):**
   - Prove the router's core mathematical invariants over ALL possible real/integer inputs using `z3` (skip gracefully only if `z3` isn't installed locally, or run with `/Users/danielsuzuki/agent_workspace/job_finder/.venv/bin/python` if needed — note in report):
     1. **Hard KV-Cache Guardrail:** No replica with `kv_cache_usage_perc >= KVThreshold (0.90)` is ever admitted when any healthy replica has `< 0.90`.
     2. **Bounded-Load Cap:** No replica exceeding `max(MinBoundedCap, ceil(1.25 * avgLoad))` is admitted when an under-cap replica exists.
     3. **Composite Score Monotonicity:** Holding `normLoad` and `kv` equal, strictly higher prefix `match` strictly increases composite score (`0.55*match - 0.30*normLoad - 0.15*kv`); holding `match` equal, strictly higher load or KV usage strictly decreases score.
     4. **Prefix Store Memory Bound:** After any sequence of inserts/evictions, `Len() <= MaxEntries` is preserved inductively.
     5. **Spillover Termination:** `GetN` clockwise ring traversal over `R` healthy replicas terminates in `<= R` steps with no duplicate replicas.

4. **Verification Gate:**
   - `gofmt -l .` clean, `go vet ./...` 0 issues, `golangci-lint run ./...` 0 issues, `go test -race -count=1 ./...` 100% passing, Z3 proofs passing (if `z3` available), and `git status` clean (committed on `master`).
   - Append `## Report (Round 4)` and set `STATUS: REPORT_READY`.


### Addendum: Record Verified Real-Hardware NVIDIA T4 `vLLM` Benchmark in `README.md`
Add a clearly labeled **"Real-Hardware Benchmark (2× `vLLM` on 1× NVIDIA T4, Colab)"** section to `README.md` (distinct from the deterministic `mockvllm` tables) with the exact verified single-run numbers below:

- **Setup:** 2 `vLLM` replicas (`Qwen/Qwen2.5-0.5B-Instruct`, `--enable-prefix-caching`, `--gpu-memory-utilization 0.42`, `--max-model-len 4096`) sharing 1× NVIDIA T4 (16 GB VRAM), warm-up pass prior to timing, unique prefix namespace per policy (8 shared ~2.4k-token system prompts, Zipf-like skew), `192` streaming requests/policy (`768` total) at concurrency `12`, `-bounded-load 1.8`, `0` errors across all policies:

| Policy | vLLM KV Hit % | P50 TTFT | P95 TTFT | P99 TTFT | Throughput (req/s) | Errors | Spillovers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `least-connections` | 93.3% | 191.4ms | 645.7ms | 1102.0ms | 16.1 | 0 | 0 |
| `round-robin` | 92.7% | 161.5ms | 651.3ms | 1373.9ms | 14.7 | 0 | 0 |
| `prefix-only` | 96.4% | 189.6ms | 365.6ms | 467.8ms | 16.6 | 0 | 0 |
| `prefix+load` | 94.8% | 178.2ms | 387.8ms | 825.2ms | 16.0 | 0 | 1 |

- **Takeaways to note honestly:** Both prefix-aware policies cut real-GPU P95 TTFT by **~40–43%** (`645.7–651.3ms → 365.6–387.8ms`) and P99 TTFT by **25–66%** (`1102–1374ms → 468–825ms`) with `0` errors. Note that both replicas shared one physical T4 GPU (single run, `-bounded-load 1.8`).
- Also copy `/tmp/kvrouter_colab_bench.ipynb` into `scripts/colab_vllm_bench.ipynb` (with `spillovers = stats['summary']['spillovers']` and `n_reqs=192`, `-bounded-load 1.8` already set) so anyone can reproduce it on Colab.
