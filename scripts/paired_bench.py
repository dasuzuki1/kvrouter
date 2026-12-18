#!/usr/bin/env python3
"""Paired, per-request-logged kvrouter benchmark against N live vLLM replicas.

Unlike run_vllm_bench.py (summary percentiles only), every run here writes:
  - <out>/raw/<scenario>_<policy>_sd<seed>.jsonl : one record per request
  - <out>/runs/<scenario>_<policy>_sd<seed>.json  : run summary + per-replica vLLM counters
so confidence intervals can be computed offline by scripts/analyze_bench.py.

Design: every policy sees the same seeded prompt sequence (paired design), policy order is
shuffled per seed, the first --warmup-reqs requests are excluded from latency stats, and
throughput is measured over the steady-state window (full concurrency, no drain tail).
"""
import argparse
import asyncio
import json
import os
import random
import re
import subprocess
import sys
import time

import aiohttp
import httpx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_vllm_bench as rvb  # noqa: E402

POLICIES = rvb.POLICIES

# Per-replica counters (summed over label sets) and gauges, across vLLM metric-name generations.
COUNTERS = {
    "prompt_tokens": ("vllm:prompt_tokens_total", "vllm:prompt_tokens"),
    "generation_tokens": ("vllm:generation_tokens_total", "vllm:generation_tokens"),
    "requests_ok": ("vllm:request_success_total", "vllm:request_success"),
    "preemptions": ("vllm:num_preemptions_total", "vllm:num_preemptions"),
    "prefix_hits": tuple(rvb.VLLM_HIT_NAMES),
    "prefix_queries": tuple(rvb.VLLM_QUERY_NAMES),
}
GAUGES = {
    "kv_usage": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
    "waiting": ("vllm:num_requests_waiting",),
    "running": ("vllm:num_requests_running",),
}


def pick(samples, names):
    """Sum over label sets of the FIRST metric name present (names are aliases across vLLM versions)."""
    for name in names:
        vals = [v for n, v in samples if n == name]
        if vals:
            return sum(vals)
    return None


async def scrape_replicas(client, ports):
    out = []
    for port in ports:
        r = await client.get(f"http://127.0.0.1:{port}/metrics", timeout=5.0)
        r.raise_for_status()
        s = rvb.parse_prometheus_samples(r.text)
        row = {k: pick(s, names) for k, names in COUNTERS.items()}
        row.update({k: pick(s, names) for k, names in GAUGES.items()})
        out.append(row)
    return out


def counter_delta(before, after):
    out = []
    for b, a in zip(before, after):
        out.append({k: (None if a[k] is None or b[k] is None else max(0.0, a[k] - b[k])) for k in COUNTERS})
    return out


async def sample_gauges(client, ports, samples, stop):
    while not stop.is_set():
        try:
            snap = await scrape_replicas(client, ports)
            samples.append({"t": time.perf_counter(), "load1": os.getloadavg()[0],
                            "replicas": [{k: r[k] for k in GAUGES} for r in snap]})
        except Exception:
            pass
        try:
            await asyncio.wait_for(stop.wait(), timeout=0.5)
        except asyncio.TimeoutError:
            pass


def steady_rps(records, warmup, concurrency):
    """Completions per second inside [send of first post-warmup req, send of req n-concurrency]."""
    ok = [r for r in records if r["status"] == "ok"]
    by_idx = sorted(records, key=lambda r: r["idx"])
    n = len(by_idx)
    hi_i = n - max(concurrency, 1)
    if hi_i <= warmup or not ok:
        return None
    t_a = by_idx[warmup]["t_send"]
    t_b = by_idx[hi_i]["t_send"]
    if t_b <= t_a:
        return None
    done = sum(1 for r in ok if t_a <= r["t_done"] <= t_b)
    return done / (t_b - t_a)


async def run_one(*, scenario, policy, seed, n_reqs, concurrency, warmup, kv_threshold,
                  bounded_load, n_prompts, zipf_s, max_tokens, ports, model, kvrouter_bin, out_dir,
                  rate=0.0, min_tokens=None):
    # The tag only makes prefixes disjoint across runs. It must not contain the policy name: anything
    # policy-dependent changes the tokenized prompt length and shifts KV block alignment (audit finding).
    # Fixed-width digits keep the token count identical across runs (Qwen tokenizes digits singly).
    tag = f"{int(time.time() * 1000) % 10**12:012d}"
    log_tag = f"{scenario}_{policy}_sd{seed}_{tag}"
    prompts = rvb.build_system_prompts(tag, n_prompts=n_prompts)
    rng = random.Random(seed)  # same prompt sequence for every policy under this seed
    zipf_all = rvb.ZipfSampler(n_prompts, s=zipf_s)
    zipf_tail = rvb.ZipfSampler(max(1, n_prompts - 1), s=zipf_s)
    idxs = [rvb.select_prompt_index(scenario, rng, zipf_all, zipf_tail) for _ in range(n_reqs)]
    # Open-loop mode: Poisson arrivals at `rate` req/s and per-request output lengths, both seeded
    # independently of the policy so every policy sees the identical arrival trace (paired design).
    trace_rng = random.Random(f"trace-{seed}-{scenario}")
    lens = [trace_rng.randint(min_tokens, max_tokens) if min_tokens else max_tokens for _ in range(n_reqs)]
    arrivals, t_arr = [], 0.0
    for _ in range(n_reqs):
        arrivals.append(t_arr)
        t_arr += trace_rng.expovariate(rate) if rate > 0 else 0.0

    backends = ",".join(f"http://127.0.0.1:{p}" for p in ports)
    log_path = f"/tmp/kvrouter_{re.sub(r'[^a-zA-Z0-9_.-]+', '_', log_tag)}.log"
    log_file = open(log_path, "w")
    proc = subprocess.Popen(
        [kvrouter_bin, "-backends", backends, "-strategy", policy, "-listen", rvb.ROUTER_ADDR,
         "-scrape-interval", "250ms", "-kv-threshold", str(kv_threshold), "-bounded-load", str(bounded_load)],
        stdout=log_file, stderr=subprocess.STDOUT,
    )
    sem = asyncio.Semaphore(concurrency)
    warm_snap = {}  # vLLM + router counters captured when request #warmup is sent
    records = []
    gauge_samples = []
    stop = asyncio.Event()
    try:
        # Inference traffic uses aiohttp: httpx's connection pool stalls for seconds when ~100+ streaming
        # requests share one host over keep-alive (P50 TTFT 1.1s/P95 5.1s vs. 17ms/46ms with aiohttp against
        # the same kvrouter + mock backends), which produced periodic "convoy" artifacts in earlier runs.
        # httpx stays for the low-concurrency metrics scrapes.
        connector = aiohttp.TCPConnector(limit=0, limit_per_host=0, force_close=False)
        async with httpx.AsyncClient() as client, aiohttp.ClientSession(
                connector=connector, timeout=aiohttp.ClientTimeout(total=180)) as session:
            await rvb.wait_router_ready(client, proc)
            before = await scrape_replicas(client, ports)
            sampler = asyncio.create_task(sample_gauges(client, ports, gauge_samples, stop))
            t0_run = time.perf_counter()

            async def send(i):
                if rate > 0:
                    await asyncio.sleep(max(0.0, arrivals[i] - (time.perf_counter() - t0_run)))
                payload = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": prompts[idxs[i]]},
                        {"role": "user", "content": f"Summarize key architectural takeaway #{i} in one concise sentence."},
                    ],
                    "max_tokens": lens[i],
                    "ignore_eos": True,
                    "temperature": 0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
                async with sem:
                    if i == warmup:
                        warm_snap["task"] = asyncio.gather(
                            scrape_replicas(client, ports), rvb.scrape_router_metrics(client))
                    rec = {"idx": i, "prompt_idx": idxs[i], "is_hot": idxs[i] == 0,
                           "t_send": time.perf_counter() - t0_run, "status": "error",
                           "ttft_ms": None, "e2e_ms": None, "n_chunks": 0, "replica": None,
                           "prompt_tokens": None, "cached_tokens": None, "completion_tokens": None}
                    t0 = time.perf_counter()
                    try:
                        async with session.post(f"{rvb.ROUTER_URL}/v1/chat/completions", json=payload) as resp:
                            rec["replica"] = resp.headers.get("X-KVRouter-Replica")
                            if resp.status != 200:
                                rec["status"] = f"http_{resp.status}"
                            else:
                                async for raw in resp.content:
                                    line = raw.decode("utf-8", "replace").strip()
                                    if not line.startswith("data: ") or line == "data: [DONE]":
                                        continue
                                    try:
                                        ev = json.loads(line[6:])
                                    except ValueError:
                                        continue
                                    ch = ev.get("choices") or []
                                    if ch and (ch[0].get("delta") or {}).get("content"):
                                        if rec["ttft_ms"] is None:
                                            rec["ttft_ms"] = (time.perf_counter() - t0) * 1000.0
                                        rec["n_chunks"] += 1
                                    u = ev.get("usage")
                                    if u:
                                        rec["prompt_tokens"] = u.get("prompt_tokens")
                                        rec["completion_tokens"] = u.get("completion_tokens")
                                        rec["cached_tokens"] = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
                                if rec["ttft_ms"] is not None:
                                    rec["status"] = "ok"
                                else:
                                    rec["status"] = "no_tokens"
                    except Exception as e:  # timeouts, resets
                        rec["status"] = f"exc_{type(e).__name__}"
                    rec["e2e_ms"] = (time.perf_counter() - t0) * 1000.0
                    rec["t_done"] = time.perf_counter() - t0_run
                    records.append(rec)

            await asyncio.gather(*(send(i) for i in range(n_reqs)))
            wall_s = time.perf_counter() - t0_run
            stop.set()
            await sampler
            after = await scrape_replicas(client, ports)
            router = await rvb.scrape_router_metrics(client)
            warm_ok = False
            if "task" in warm_snap:
                try:
                    before_w, router_w = await warm_snap["task"]
                    warm_ok = True
                except Exception as e:  # a slow /metrics must not discard the run (audit 2 #1)
                    print(f"warmup snapshot failed ({type(e).__name__}); counters include warmup", flush=True)
            if warm_ok:
                before = before_w
                d_sum = router["match_sum"] - router_w["match_sum"]
                d_cnt = router["match_count"] - router_w["match_count"]
                router = {**router, "pred_match_pct": (100.0 * d_sum / d_cnt) if d_cnt > 0 else 0.0,
                          "spillovers": router["spillovers"] - router_w["spillovers"]}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_file.close()

    records.sort(key=lambda r: r["idx"])
    measured = [r for r in records if r["idx"] >= warmup]
    ok = [r for r in measured if r["status"] == "ok"]
    ttft = [r["ttft_ms"] for r in ok]
    tpot = [(r["e2e_ms"] - r["ttft_ms"]) / (r["completion_tokens"] - 1)
            for r in ok if (r["completion_tokens"] or 0) > 1]
    e2e = [r["e2e_ms"] for r in ok]
    deltas = counter_delta(before, after)
    pt = [r["prompt_tokens"] for r in ok if r["prompt_tokens"] is not None and r["cached_tokens"] is not None]
    ct = [r["cached_tokens"] for r in ok if r["prompt_tokens"] is not None and r["cached_tokens"] is not None]
    hits = sum(d["prefix_hits"] or 0 for d in deltas)
    queries = sum(d["prefix_queries"] or 0 for d in deltas)
    kv_aware = policy.startswith("prefix")  # KV-blind policies run no prefix prediction
    pred_err = (router["pred_match_pct"] - (100.0 * hits / queries if queries else 0.0)) if kv_aware else None

    def peak(key):
        vals = [r[key] for s in gauge_samples for r in s["replicas"] if r[key] is not None]
        return max(vals) if vals else None

    summary = {
        "scenario": scenario, "policy": policy, "seed": seed, "n_reqs": n_reqs, "warmup": warmup,
        "concurrency": concurrency, "rate": rate, "arrival": "poisson" if rate > 0 else "closed",
        "min_tokens": min_tokens, "kv_threshold": kv_threshold, "bounded_load": bounded_load,
        "replicas": len(ports), "model": model, "max_tokens": max_tokens,
        "n_measured": len(measured), "n_ok": len(ok),
        "errors": sum(1 for r in records if r["status"] != "ok"),
        "ttft_p50_ms": rvb.pct(ttft, 50), "ttft_p95_ms": rvb.pct(ttft, 95), "ttft_p99_ms": rvb.pct(ttft, 99),
        "ttft_mean_ms": (sum(ttft) / len(ttft)) if ttft else None,
        "ttft_under_2s_pct": (100.0 * sum(t < 2000 for t in ttft) / len(ttft)) if ttft else None,
        "ttft_under_5s_pct": (100.0 * sum(t < 5000 for t in ttft) / len(ttft)) if ttft else None,
        "tpot_p50_ms": rvb.pct(tpot, 50), "e2e_p95_ms": rvb.pct(e2e, 95),
        "rps_steady": steady_rps(records, warmup, 0 if rate > 0 else concurrency),
        "ttft_under_1s_pct": (100.0 * sum(t < 1000 for t in ttft) / len(ttft)) if ttft else None,
        "rps_wall": sum(1 for r in records if r["status"] == "ok") / wall_s,
        "kv_hit_pct_tokens": (100.0 * sum(ct) / sum(pt)) if pt and sum(pt) else None,
        "prefill_tokens_computed": (sum(pt) - sum(ct)) if pt else None,
        "prompt_tokens_measured": sum(pt) if pt else None,
        "kv_hit_pct_counters": (100.0 * hits / queries) if queries else None,
        "counters_exclude_warmup": warm_ok,
        "pred_match_pct": router["pred_match_pct"] if kv_aware else None, "pred_err_pp": pred_err,
        "spillovers": router["spillovers"],
        "replica_requests": [d["requests_ok"] for d in deltas],
        "replica_preemptions": [d["preemptions"] for d in deltas],
        "replica_prompt_tokens": [d["prompt_tokens"] for d in deltas],
        "peak_waiting": peak("waiting"), "peak_kv_usage": peak("kv_usage"),
        "wall_s": wall_s,
    }

    name = f"{scenario}_{policy.replace('+', 'plus')}_sd{seed}" + (f"_r{rate:g}" if rate > 0 else "")
    os.makedirs(os.path.join(out_dir, "raw"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "runs"), exist_ok=True)
    with open(os.path.join(out_dir, "raw", name + ".jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(out_dir, "runs", name + ".json"), "w") as f:
        json.dump({"summary": summary, "gauges": gauge_samples}, f)
    return summary


def launch(model, ports, blocks, extra):
    gpus = rvb.detect_gpus()
    # No silent fallback: without --enable-prompt-tokens-details the per-request cached_tokens (and the
    # kv_hit_tokens / prefill primaries) disappear, so fail loudly instead.
    return rvb.launch_vllm_replicas(model, ports, len(gpus), blocks, extra_args=extra), list(extra)


async def main_async(args, on_run_done=None):
    ports = tuple(8001 + i for i in range(args.replicas))
    procs, used_extra = launch(args.model, ports, args.num_gpu_blocks_override, ["--enable-prompt-tokens-details"])
    results = []
    try:
        for seed in args.seeds:
            for rate in args.rates:
                for scenario in args.scenarios:
                    order = list(args.policies)
                    if args.shuffle_policies:
                        # Cyclic Latin square: each policy occupies each position once per len(policies) seeds.
                        k = (seed - 1 + (1 if scenario == "B" else 0)) % len(order)
                        order = order[k:] + order[:k]
                    for policy in order:
                        t = time.time()
                        try:
                            s = await run_one(
                                scenario=scenario, policy=policy, seed=seed, n_reqs=args.n_reqs,
                                concurrency=args.concurrency, warmup=args.warmup_reqs,
                                kv_threshold=args.kv_threshold, bounded_load=args.bounded_load,
                                n_prompts=args.n_prompts, zipf_s=args.zipf_s, max_tokens=args.max_tokens,
                                ports=ports, model=args.model, kvrouter_bin=os.path.abspath(args.kvrouter_bin),
                                out_dir=args.out_dir, rate=rate, min_tokens=args.min_tokens,
                            )
                        except Exception as e:  # keep the rest of the seed's runs (audit 2 #1)
                            print(f"[{scenario} sd{seed} {policy}] RUN FAILED: {e!r}", flush=True)
                            continue
                        s["vllm_extra_args"] = used_extra
                        results.append(s)
                        print(f"[{scenario} sd{seed} r{rate:g} {policy:17s}] p95={s['ttft_p95_ms']:.0f}ms "
                              f"p50={s['ttft_p50_ms']:.0f}ms rps={s['rps_steady'] or 0:.2f} "
                              f"hit={s['kv_hit_pct_counters'] or 0:.1f}% err={s['errors']} "
                              f"split={s['replica_requests']} ({time.time() - t:.0f}s)", flush=True)
                        if on_run_done:
                            on_run_done()
    finally:
        rvb.stop_vllm_replicas(procs)
    return results


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--replicas", type=int, default=4)
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--num-gpu-blocks-override", type=int, default=1500)
    p.add_argument("--kvrouter-bin", default="bin/kvrouter")
    p.add_argument("--out-dir", default="results/paired")
    p.add_argument("--scenarios", default="A,B", type=lambda s: s.split(","))
    p.add_argument("--policies", default=",".join(POLICIES), type=lambda s: s.split(","))
    p.add_argument("--seeds", default="1", type=lambda s: [int(x) for x in s.split(",")])
    p.add_argument("--n-reqs", type=int, default=1000)
    p.add_argument("--warmup-reqs", type=int, default=100)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--kv-threshold", type=float, default=0.90)
    p.add_argument("--bounded-load", type=float, default=1.25)
    p.add_argument("--n-prompts", type=int, default=48)
    p.add_argument("--zipf-s", type=float, default=1.1)
    p.add_argument("--max-tokens", type=int, default=24)
    p.add_argument("--min-tokens", type=int, default=None, help="if set, output length ~ U[min,max] per request")
    p.add_argument("--rates", default="0", type=lambda s: [float(x) for x in s.split(",")],
                   help="Poisson arrival rates in req/s (0 = closed loop at --concurrency)")
    p.add_argument("--no-shuffle-policies", dest="shuffle_policies", action="store_false")
    args = p.parse_args(argv)
    for pol in args.policies:
        if pol not in POLICIES:
            p.error(f"unknown policy {pol}")
    return args


if __name__ == "__main__":
    a = parse_args()
    out = asyncio.run(main_async(a))
    print(json.dumps(out, indent=1, default=str))
