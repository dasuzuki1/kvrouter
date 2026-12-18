# Paired benchmark summary

- Model `Qwen/Qwen2.5-3B-Instruct`, 4 replicas, concurrency 128, 3000 requests/run (400 warmup excluded), seeds [1, 2, 3, 4, 5]; inference on per-seed paired effects (t-test + exact sign-flip)


## Scenario A — mean `[min–max]` across seeds

| Policy | P50 TTFT | P95 TTFT | P99 TTFT | TTFT < 2s | Steady req/s | KV hit (tokens) | KV hit (counters) | Pred err | Spillovers | Errors | Preemptions | Replica share % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `least-connections` | 192ms `[166–219]` | 588ms `[575–603]` | 802ms `[790–839]` | 100.0% `[100.0–100.0]` | 43.65 `[42.77–44.72]` | 83.2% `[82.2–84.6]` | 83.2% `[82.2–84.6]` | — | 0.0 `[0.0–0.0]` | 0.0 `[0.0–0.0]` | 0.0 | [25.5, 24.8, 24.2, 25.4] |
| `round-robin` | 187ms `[178–197]` | 589ms `[569–605]` | 821ms `[782–862]` | 100.0% `[100.0–100.0]` | 41.68 `[40.66–42.61]` | 83.1% `[82.2–84.3]` | 83.1% `[82.3–84.3]` | — | 0.0 `[0.0–0.0]` | 0.0 `[0.0–0.0]` | 0.0 | [24.9, 24.8, 25.2, 25.0] |
| `prefix-only` | 201ms `[154–306]` | 324ms `[271–386]` | 451ms `[384–480]` | 100.0% `[100.0–100.0]` | 49.10 `[37.02–58.18]` | 98.3% `[98.2–98.5]` | 98.3% `[98.2–98.5]` | 0.9 pp `[0.8–0.9]` | 0.0 `[0.0–0.0]` | 0.0 `[0.0–0.0]` | 0.0 | [26.7, 10.2, 27.3, 35.7] |
| `prefix+load` | 140ms `[139–141]` | 182ms `[176–185]` | 374ms `[361–381]` | 100.0% `[100.0–100.0]` | 66.71 `[66.31–67.53]` | 98.3% `[98.2–98.4]` | 98.3% `[98.2–98.4]` | 0.9 pp `[0.9–0.9]` | 1.2 `[0.0–4.0]` | 0.0 `[0.0–0.0]` | 0.0 | [24.8, 24.7, 25.2, 25.3] |

## Scenario B — mean `[min–max]` across seeds

| Policy | P50 TTFT | P95 TTFT | P99 TTFT | TTFT < 2s | Steady req/s | KV hit (tokens) | KV hit (counters) | Pred err | Spillovers | Errors | Preemptions | Replica share % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `least-connections` | 144ms `[143–145]` | 380ms `[377–385]` | 585ms `[577–591]` | 100.0% `[100.0–100.0]` | 56.79 `[55.76–57.45]` | 92.7% `[92.1–93.2]` | 92.7% `[92.1–93.2]` | — | 0.0 `[0.0–0.0]` | 0.0 `[0.0–0.0]` | 0.0 | [25.4, 24.6, 25.2, 24.8] |
| `round-robin` | 146ms `[144–149]` | 397ms `[382–421]` | 580ms `[541–620]` | 100.0% `[100.0–100.0]` | 53.77 `[53.13–54.25]` | 92.7% `[92.3–92.9]` | 92.7% `[92.3–92.9]` | — | 0.0 `[0.0–0.0]` | 0.0 `[0.0–0.0]` | 0.0 | [25.0, 24.9, 25.1, 25.0] |
| `prefix-only` | 370ms `[363–385]` | 476ms `[404–574]` | 682ms `[641–709]` | 100.0% `[100.0–100.0]` | 29.96 `[26.97–31.12]` | 97.4% `[97.3–97.5]` | 97.4% `[97.3–97.5]` | 0.9 pp `[0.9–0.9]` | 0.0 `[0.0–0.0]` | 0.0 `[0.0–0.0]` | 0.0 | [35.9, 25.7, 18.8, 19.7] |
| `prefix+load` | 145ms `[141–150]` | 310ms `[283–340]` | 387ms `[370–395]` | 100.0% `[100.0–100.0]` | 65.30 `[63.09–66.63]` | 97.3% `[97.0–97.5]` | 97.3% `[97.0–97.5]` | 0.9 pp `[0.8–0.9]` | 4.6 `[0.0–9.0]` | 0.0 `[0.0–0.0]` | 0.0 | [22.8, 24.8, 25.9, 26.6] |

## Pre-registered primary comparisons (Holm-corrected)

| Scen. | Metric | Comparison | Effect | 95% CI (t) | Same sign | p (t) | p (t, Holm) | p (sign-flip) | Significant |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| B | `ttft_p95` | `prefix+load` vs `round-robin` | -22.0% | [-30.1, -12.9]% | 5/5 | 0.0033 | 0.0066 | 0.0625 | **yes** |
| B | `ttft_p95` | `prefix+load` vs `prefix-only` | -34.5% | [-46.7, -19.4]% | 5/5 | 0.0047 | 0.0066 | 0.0625 | **yes** |
| B | `rps_steady` | `prefix+load` vs `round-robin` | +21.4% | [+17.5, +25.5]% | 5/5 | 0.0001 | 0.0003 | 0.0625 | **yes** |
| A | `kv_hit_tokens` | `prefix+load` vs `round-robin` | +15.2 pp | [+14.3, +16.1] pp | 5/5 | 0.0000 | 0.0000 | 0.0625 | **yes** |
| B | `kv_hit_tokens` | `prefix+load` vs `round-robin` | +4.6 pp | [+4.4, +4.8] pp | 5/5 | 0.0000 | 0.0000 | 0.0625 | **yes** |
| A | `prefill_per_req` | `prefix+load` vs `round-robin` | -89.7% | [-90.6, -88.8]% | 5/5 | 0.0000 | 0.0000 | 0.0625 | **yes** |
| B | `prefill_per_req` | `prefix+load` vs `round-robin` | -62.9% | [-64.4, -61.4]% | 5/5 | 0.0000 | 0.0000 | 0.0625 | **yes** |
| A | `ttft_p95` | `prefix+load` vs `round-robin` | -69.2% | [-70.4, -68.0]% | 5/5 | 0.0000 | 0.0000 | 0.0625 | **yes** |

_Notes: p (sign-flip) is a robustness check only; with n seeds it cannot go below 2/2^n. `prefill_per_req` = uncached prompt tokens at first admission (vLLM excludes post-preemption re-prefill). Router prediction error has a ~1-3 pp structural offset (256-byte chunks vs. 16-token blocks); it is not a between-policy bias._

## Exploratory comparisons (uncorrected)

| Scen. | Metric | Comparison | Effect | 95% CI (t) | Same sign | p (t) | p (t, Holm) | p (sign-flip) | Significant |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| A | `ttft_p50` | `prefix+load` vs `least-connections` | -26.6% | [-35.4, -16.7]% | 5/5 | 0.0024 | — | 0.0625 | — |
| A | `ttft_p95` | `prefix+load` vs `least-connections` | -69.1% | [-70.5, -67.7]% | 5/5 | 0.0000 | — | 0.0625 | — |
| A | `ttft_p99` | `prefix+load` vs `least-connections` | -53.4% | [-56.0, -50.5]% | 5/5 | 0.0000 | — | 0.0625 | — |
| A | `ttft_mean` | `prefix+load` vs `least-connections` | -46.8% | [-49.2, -44.2]% | 5/5 | 0.0000 | — | 0.0625 | — |
| A | `ttft_under_2s` | `prefix+load` vs `least-connections` | +0.0 pp | [+0.0, +0.0] pp | 0/5 | 1.0000 | — | 1.0000 | — |
| A | `kv_hit_tokens` | `prefix+load` vs `least-connections` | +15.1 pp | [+13.9, +16.3] pp | 5/5 | 0.0000 | — | 0.0625 | — |
| A | `prefill_per_req` | `prefix+load` vs `least-connections` | -89.7% | [-90.7, -88.5]% | 5/5 | 0.0000 | — | 0.0625 | — |
| A | `rps_steady` | `prefix+load` vs `least-connections` | +52.8% | [+49.0, +56.8]% | 5/5 | 0.0000 | — | 0.0625 | — |
| A | `kv_hit_counters` | `prefix+load` vs `least-connections` | +15.1 pp | [+13.9, +16.3] pp | 5/5 | 0.0000 | — | 0.0625 | — |
| A | `ttft_p50` | `prefix+load` vs `round-robin` | -24.8% | [-28.2, -21.3]% | 5/5 | 0.0001 | — | 0.0625 | — |
| A | `ttft_p99` | `prefix+load` vs `round-robin` | -54.4% | [-57.1, -51.5]% | 5/5 | 0.0000 | — | 0.0625 | — |
| A | `ttft_mean` | `prefix+load` vs `round-robin` | -44.4% | [-46.4, -42.4]% | 5/5 | 0.0000 | — | 0.0625 | — |
| A | `ttft_under_2s` | `prefix+load` vs `round-robin` | +0.0 pp | [+0.0, +0.0] pp | 0/5 | 1.0000 | — | 1.0000 | — |
| A | `rps_steady` | `prefix+load` vs `round-robin` | +60.1% | [+56.9, +63.3]% | 5/5 | 0.0000 | — | 0.0625 | — |
| A | `kv_hit_counters` | `prefix+load` vs `round-robin` | +15.2 pp | [+14.3, +16.1] pp | 5/5 | 0.0000 | — | 0.0625 | — |
| A | `ttft_p50` | `prefix+load` vs `prefix-only` | -27.8% | [-49.4, +3.2]% | 5/5 | 0.0645 | — | 0.0625 | — |
| A | `ttft_p95` | `prefix+load` vs `prefix-only` | -43.5% | [-52.3, -33.0]% | 5/5 | 0.0007 | — | 0.0625 | — |
| A | `ttft_p99` | `prefix+load` vs `prefix-only` | -16.7% | [-26.3, -5.9]% | 5/5 | 0.0141 | — | 0.0625 | — |
| A | `ttft_mean` | `prefix+load` vs `prefix-only` | -24.0% | [-37.6, -7.6]% | 5/5 | 0.0176 | — | 0.0625 | — |
| A | `ttft_under_2s` | `prefix+load` vs `prefix-only` | +0.0 pp | [+0.0, +0.0] pp | 0/5 | 1.0000 | — | 1.0000 | — |
| A | `kv_hit_tokens` | `prefix+load` vs `prefix-only` | -0.0 pp | [-0.1, +0.0] pp | 3/5 | 0.0993 | — | 0.2500 | — |
| A | `prefill_per_req` | `prefix+load` vs `prefix-only` | +1.8% | [-0.5, +4.2]% | 3/5 | 0.0939 | — | 0.2500 | — |
| A | `rps_steady` | `prefix+load` vs `prefix-only` | +37.5% | [+10.7, +70.8]% | 5/5 | 0.0150 | — | 0.0625 | — |
| A | `kv_hit_counters` | `prefix+load` vs `prefix-only` | -0.0 pp | [-0.1, +0.0] pp | 4/5 | 0.0866 | — | 0.1250 | — |
| B | `ttft_p50` | `prefix+load` vs `least-connections` | +0.4% | [-2.5, +3.5]% | 3/5 | 0.7160 | — | 0.7500 | — |
| B | `ttft_p95` | `prefix+load` vs `least-connections` | -18.6% | [-25.9, -10.5]% | 5/5 | 0.0037 | — | 0.0625 | — |
| B | `ttft_p99` | `prefix+load` vs `least-connections` | -34.0% | [-36.4, -31.5]% | 5/5 | 0.0000 | — | 0.0625 | — |
| B | `ttft_mean` | `prefix+load` vs `least-connections` | -21.2% | [-24.1, -18.2]% | 5/5 | 0.0001 | — | 0.0625 | — |
| B | `ttft_under_2s` | `prefix+load` vs `least-connections` | +0.0 pp | [+0.0, +0.0] pp | 0/5 | 1.0000 | — | 1.0000 | — |
| B | `kv_hit_tokens` | `prefix+load` vs `least-connections` | +4.6 pp | [+4.3, +4.9] pp | 5/5 | 0.0000 | — | 0.0625 | — |
| B | `prefill_per_req` | `prefix+load` vs `least-connections` | -62.8% | [-63.5, -62.1]% | 5/5 | 0.0000 | — | 0.0625 | — |
| B | `rps_steady` | `prefix+load` vs `least-connections` | +15.0% | [+12.7, +17.3]% | 5/5 | 0.0000 | — | 0.0625 | — |
| B | `kv_hit_counters` | `prefix+load` vs `least-connections` | +4.6 pp | [+4.3, +4.9] pp | 5/5 | 0.0000 | — | 0.0625 | — |
| B | `ttft_p50` | `prefix+load` vs `round-robin` | -1.0% | [-5.2, +3.3]% | 3/5 | 0.5441 | — | 0.5625 | — |
| B | `ttft_p99` | `prefix+load` vs `round-robin` | -33.2% | [-38.9, -27.0]% | 5/5 | 0.0002 | — | 0.0625 | — |
| B | `ttft_mean` | `prefix+load` vs `round-robin` | -19.3% | [-23.5, -14.8]% | 5/5 | 0.0004 | — | 0.0625 | — |
| B | `ttft_under_2s` | `prefix+load` vs `round-robin` | +0.0 pp | [+0.0, +0.0] pp | 0/5 | 1.0000 | — | 1.0000 | — |
| B | `kv_hit_counters` | `prefix+load` vs `round-robin` | +4.6 pp | [+4.4, +4.8] pp | 5/5 | 0.0000 | — | 0.0625 | — |
| B | `ttft_p50` | `prefix+load` vs `prefix-only` | -60.9% | [-62.4, -59.4]% | 5/5 | 0.0000 | — | 0.0625 | — |
| B | `ttft_p99` | `prefix+load` vs `prefix-only` | -43.3% | [-47.4, -38.9]% | 5/5 | 0.0000 | — | 0.0625 | — |
| B | `ttft_mean` | `prefix+load` vs `prefix-only` | -51.0% | [-54.6, -47.1]% | 5/5 | 0.0000 | — | 0.0625 | — |
| B | `ttft_under_2s` | `prefix+load` vs `prefix-only` | +0.0 pp | [+0.0, +0.0] pp | 0/5 | 1.0000 | — | 1.0000 | — |
| B | `kv_hit_tokens` | `prefix+load` vs `prefix-only` | -0.1 pp | [-0.2, +0.0] pp | 4/5 | 0.0705 | — | 0.1250 | — |
| B | `prefill_per_req` | `prefix+load` vs `prefix-only` | +4.3% | [-0.4, +9.2]% | 4/5 | 0.0630 | — | 0.1250 | — |
| B | `rps_steady` | `prefix+load` vs `prefix-only` | +118.2% | [+100.8, +137.2]% | 5/5 | 0.0000 | — | 0.0625 | — |
| B | `kv_hit_counters` | `prefix+load` vs `prefix-only` | -0.1 pp | [-0.3, -0.0] pp | 4/5 | 0.0477 | — | 0.1250 | — |
