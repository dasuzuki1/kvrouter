#!/usr/bin/env python3
"""Headless real-GPU vLLM benchmark runner for kvrouter (AWS EC2 / multi-GPU Linux).

Runs the full 6-part evaluation against N live vLLM replicas (1 replica per physical GPU
when >= N GPUs are present, or shared-GPU fallback on 1-GPU instances):
  - Scenario A: 48-prompt Zipfian eviction workload (--num-gpu-blocks-override 1500)
  - Scenario B: 70% hot-prefix burst (demonstrates bounded-load spillover)
  - Router Prediction Accuracy (predicted prefix match vs. vLLM actual cache hits)
  - 3-seed concurrency sweep (c in {4,8,12,16,24,32}) + PNG chart with min-max bands
  - 3x3 threshold sensitivity sweep (kvThreshold x boundedLoad)
"""
import argparse
import io
import sys
import urllib.request
from contextlib import redirect_stdout

import asyncio
import bisect
import json
import math
import os
import random
import re
import subprocess
import time
import httpx

ROUTER_ADDR = "127.0.0.1:18080"
ROUTER_URL = f"http://{ROUTER_ADDR}"
POLICIES = ("least-connections", "round-robin", "prefix-only", "prefix+load")

PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|NaN|[+-]?Inf)$"
)

VLLM_HIT_NAMES = {
    "vllm:prefix_cache_hits_total",
    "vllm:prefix_cache_hits",
    "vllm:gpu_prefix_cache_hits_total",
    "vllm:gpu_prefix_cache_hits",
}
VLLM_QUERY_NAMES = {
    "vllm:prefix_cache_queries_total",
    "vllm:prefix_cache_queries",
    "vllm:gpu_prefix_cache_queries_total",
    "vllm:gpu_prefix_cache_queries",
}

def pct(vals, p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(p / 100.0 * len(s)) - 1))
    return s[idx]

def build_system_prompts(run_tag: str, n_prompts: int = 48):
    """Generate n_prompts distinct ~2.4k-token system prompts isolated by run_tag."""
    base_chunk = (
        "Distributed LLM inference architecture note covering paged KV-cache memory blocks, "
        "prefix-aware routing, bounded-load consistent hashing, and tail-latency SLOs. "
    )
    # ~161 chars (~36-40 tokens) * 60 chunks ~= 9.7k chars (~2,400 tokens) per system prompt.
    return [
        f"[run={run_tag}|prompt={i:02d}] System knowledge base #{i}: "
        + f"(doc-id-{i:02d}-{run_tag}) "
        + (base_chunk * 60)
        for i in range(n_prompts)
    ]

class ZipfSampler:
    def __init__(self, n_items: int, s: float = 1.1):
        weights = [1.0 / ((k + 1) ** s) for k in range(n_items)]
        total = sum(weights)
        self.cdf = []
        acc = 0.0
        for w in weights:
            acc += w / total
            self.cdf.append(acc)
        self.cdf[-1] = 1.0

    def sample(self, rng: random.Random) -> int:
        return bisect.bisect_left(self.cdf, rng.random())

def select_prompt_index(scenario: str, rng: random.Random, zipf_all: ZipfSampler, zipf_tail: ZipfSampler) -> int:
    if scenario == "A":
        return zipf_all.sample(rng)
    if scenario == "B":
        if rng.random() < 0.70:
            return 0
        return 1 + zipf_tail.sample(rng)
    raise ValueError(f"Unknown scenario: {scenario}")

def parse_prometheus_samples(text: str):
    samples = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = PROM_LINE_RE.match(line)
        if not m:
            continue
        name, val_str = m.group(1), m.group(2)
        try:
            val = float(val_str)
        except ValueError:
            continue
        if math.isfinite(val):
            samples.append((name, val))
    return samples

async def scrape_vllm_prefix_counters(client: httpx.AsyncClient):
    """Scrape vLLM prefix cache hits & queries across both replicas (v0 and v1 metric names)."""
    total_hits = 0.0
    total_queries = 0.0
    for port in VLLM_PORTS:
        resp = await client.get(f"http://127.0.0.1:{port}/metrics", timeout=5.0)
        resp.raise_for_status()
        samples = parse_prometheus_samples(resp.text)

        # Prefer exact known v0/v1 counter names; fallback to suffix match excluding _created.
        replica_hits = [v for name, v in samples if name in VLLM_HIT_NAMES]
        if not replica_hits:
            replica_hits = [
                v for name, v in samples
                if not name.endswith("_created")
                and (name.endswith("prefix_cache_hits_total") or name.endswith("prefix_cache_hits"))
            ]
        replica_queries = [v for name, v in samples if name in VLLM_QUERY_NAMES]
        if not replica_queries:
            replica_queries = [
                v for name, v in samples
                if not name.endswith("_created")
                and (name.endswith("prefix_cache_queries_total") or name.endswith("prefix_cache_queries"))
            ]

        total_hits += sum(replica_hits)
        total_queries += sum(replica_queries)
    return total_hits, total_queries

async def scrape_router_metrics(client: httpx.AsyncClient):
    """Scrape kvrouter's predicted prefix match ratio histogram and /api/stats spillovers."""
    m_resp = await client.get(f"{ROUTER_URL}/metrics", timeout=5.0)
    m_resp.raise_for_status()
    match_sum = 0.0
    match_count = 0.0
    for name, val in parse_prometheus_samples(m_resp.text):
        if name == "kvrouter_prefix_match_ratio_sum":
            match_sum = val
        elif name == "kvrouter_prefix_match_ratio_count":
            match_count = val

    stats = (await client.get(f"{ROUTER_URL}/api/stats", timeout=5.0)).json()
    spillovers = int(stats.get("summary", {}).get("spillovers", 0))
    pred_match_pct = (100.0 * match_sum / match_count) if match_count > 0 else 0.0
    return {
        "match_sum": match_sum,
        "match_count": int(match_count),
        "pred_match_pct": pred_match_pct,
        "spillovers": spillovers,
    }

async def wait_router_ready(client: httpx.AsyncClient, proc: subprocess.Popen, timeout_s: float = 10.0):
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"kvrouter exited early with code {proc.returncode}")
        try:
            r = await client.get(f"{ROUTER_URL}/api/stats", timeout=1.0)
            if r.status_code == 200:
                return
        except Exception:
            await asyncio.sleep(0.1)
    raise RuntimeError("Timed out waiting for kvrouter /api/stats")

async def run_policy(
    strategy: str,
    scenario: str = "A",
    n_reqs: int = 240,
    concurrency: int = 12,
    seed: int = 42,
    kv_threshold: float = 0.90,
    bounded_load: float = 1.25,
    n_prompts: int = 48,
    zipf_s: float = 1.1,
    run_tag: str = "",
):
    tag = run_tag or f"s{scenario}_{strategy}_c{concurrency}_sd{seed}_kv{kv_threshold}_bl{bounded_load}_{int(time.time() * 1000)}"
    system_prompts = build_system_prompts(tag, n_prompts=n_prompts)
    zipf_all = ZipfSampler(n_prompts, s=zipf_s)
    zipf_tail = ZipfSampler(max(1, n_prompts - 1), s=zipf_s)

    log_path = f"/tmp/kvrouter_{re.sub(r'[^a-zA-Z0-9_.-]+', '_', tag)}.log"
    log_file = open(log_path, "w")
    proc = subprocess.Popen(
        [
            KVROUTER_BIN,
            "-backends", BACKENDS_CSV,
            "-strategy", strategy,
            "-listen", ROUTER_ADDR,
            "-scrape-interval", "250ms",
            "-kv-threshold", str(kv_threshold),
            "-bounded-load", str(bounded_load),
        ],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )

    rng = random.Random(seed)
    prompt_indices = [select_prompt_index(scenario, rng, zipf_all, zipf_tail) for _ in range(n_reqs)]
    sem = asyncio.Semaphore(concurrency)
    ttfts = []
    errors = 0

    try:
        async with httpx.AsyncClient(limits=httpx.Limits(max_connections=concurrency + 16, max_keepalive_connections=concurrency + 8)) as client:
            await wait_router_ready(client, proc)
            h0, q0 = await scrape_vllm_prefix_counters(client)
            t_start = time.perf_counter()

            async def send_one(req_idx: int):
                nonlocal errors
                sys_prompt = system_prompts[prompt_indices[req_idx]]
                payload = {
                    "model": MODEL,
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": f"Summarize key architectural takeaway #{req_idx} in one concise sentence."},
                    ],
                    "max_tokens": 24,
                    "temperature": 0,
                    "stream": True,
                }
                async with sem:
                    t0 = time.perf_counter()
                    try:
                        async with client.stream(
                            "POST",
                            f"{ROUTER_URL}/v1/chat/completions",
                            json=payload,
                            timeout=90.0,
                        ) as resp:
                            if resp.status_code != 200:
                                errors += 1
                                return
                            first_tok_ms = None
                            async for line in resp.aiter_lines():
                                if line.startswith("data: ") and line != "data: [DONE]":
                                    if first_tok_ms is None:
                                        first_tok_ms = (time.perf_counter() - t0) * 1000.0
                            if first_tok_ms is not None:
                                ttfts.append(first_tok_ms)
                            else:
                                errors += 1
                    except Exception:
                        errors += 1

            await asyncio.gather(*(send_one(i) for i in range(n_reqs)))
            elapsed = max(1e-6, time.perf_counter() - t_start)
            h1, q1 = await scrape_vllm_prefix_counters(client)
            router_m = await scrape_router_metrics(client)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_file.close()

    delta_h = max(0.0, h1 - h0)
    delta_q = max(0.0, q1 - q0)
    kv_hit_pct = (100.0 * delta_h / delta_q) if delta_q > 0 else 0.0
    pred_match_pct = router_m["pred_match_pct"]
    pred_err_pp = pred_match_pct - kv_hit_pct
    pred_accuracy_pct = max(0.0, 100.0 - abs(pred_err_pp))

    return {
        "scenario": scenario,
        "policy": strategy,
        "n_reqs": n_reqs,
        "concurrency": concurrency,
        "seed": seed,
        "kv_threshold": kv_threshold,
        "bounded_load": bounded_load,
        "kv_hit_pct": round(kv_hit_pct, 2),
        "pred_match_pct": round(pred_match_pct, 2),
        "pred_err_pp": round(pred_err_pp, 2),
        "pred_accuracy_pct": round(pred_accuracy_pct, 2),
        "p50_ms": round(pct(ttfts, 50), 2),
        "p95_ms": round(pct(ttfts, 95), 2),
        "p99_ms": round(pct(ttfts, 99), 2),
        "rps": round((n_reqs - errors) / elapsed, 2),
        "errors": errors,
        "spillovers": router_m["spillovers"],
        "vllm_hits_delta": delta_h,
        "vllm_queries_delta": delta_q,
    }

def print_markdown_table(title: str, rows):
    print(f"\n### {title}\n")
    print("| Policy | Actual vLLM KV Hit % | Router Pred Match % | Pred Accuracy % | P50 TTFT | P95 TTFT | P99 TTFT | RPS | Errors | Spillovers |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        print(
            f"| `{r['policy']}` | {r['kv_hit_pct']:.1f}% | {r['pred_match_pct']:.1f}% | "
            f"{r['pred_accuracy_pct']:.1f}% | {r['p50_ms']:.1f}ms | {r['p95_ms']:.1f}ms | "
            f"{r['p99_ms']:.1f}ms | {r['rps']:.1f} | {r['errors']} | {r['spillovers']} |"
        )

print("Workload harness and dual metrics collector ready.")

def detect_gpus():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    return [line.strip() for line in out.splitlines() if line.strip()]


def launch_vllm_replicas(model: str, ports, num_gpus: int, blocks_override: int, extra_args=()):
    procs = []
    for idx, port in enumerate(ports):
        gpu_id = idx if num_gpus >= len(ports) else (idx % num_gpus)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        log_path = f"/tmp/vllm_gpu{gpu_id}_{port}.log"
        cmd = [
            "vllm", "serve", model,
            "--port", str(port),
            "--enable-prefix-caching",
            "--num-gpu-blocks-override", str(blocks_override),
            "--max-model-len", "4096",
            "--disable-log-requests",
            *extra_args,
        ]
        if num_gpus < len(ports):
            util = max(0.25, round(0.84 / math.ceil(len(ports) / num_gpus), 2))
            cmd.extend(["--gpu-memory-utilization", str(util)])
        log_file = open(log_path, "w")
        proc = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)
        procs.append((gpu_id, port, proc, log_path))
        print(f"Started vLLM on GPU {gpu_id} -> 127.0.0.1:{port} (log: {log_path})", flush=True)

    for gpu_id, port, proc, log_path in procs:
        for _ in range(240):
            if proc.poll() is not None:
                tail = open(log_path).read()[-2000:]
                raise RuntimeError(f"vLLM GPU {gpu_id} (:{port}) exited early (code={proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        print(f"vLLM GPU {gpu_id} (:{port}) /health OK!", flush=True)
                        break
            except Exception:
                time.sleep(2)
        else:
            tail = open(log_path).read()[-2000:]
            raise RuntimeError(f"vLLM GPU {gpu_id} (:{port}) timed out waiting for /health:\n{tail}")

    with httpx.Client(timeout=60.0) as client:
        for _, port, _, _ in procs:
            for i in range(4):
                r = client.post(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": f"Warmup ping {i}"}],
                        "max_tokens": 8,
                        "temperature": 0,
                    },
                )
                r.raise_for_status()
    print("All vLLM replicas warmed up and ready.", flush=True)
    return procs


def stop_vllm_replicas(procs):
    for gpu_id, port, proc, _ in procs:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        print(f"Stopped vLLM GPU {gpu_id} (:{port}).", flush=True)


async def run_all(args):
    global MODEL, VLLM_PORTS, BACKENDS_CSV, KVROUTER_BIN, RESULTS_DIR, NUM_GPUS, GPU_LABEL

    gpus = detect_gpus()
    if not gpus:
        raise RuntimeError("No NVIDIA GPUs detected via nvidia-smi")
    NUM_GPUS = len(gpus)
    gpu_name = gpus[0].split(",")[1].strip() if "," in gpus[0] else gpus[0]
    if NUM_GPUS >= args.replicas:
        GPU_LABEL = f"{args.replicas}x Isolated {gpu_name}"
    else:
        GPU_LABEL = f"{NUM_GPUS}x Shared {gpu_name} ({args.replicas} Replicas)"

    MODEL = args.model
    VLLM_PORTS = tuple(8001 + i for i in range(args.replicas))
    BACKENDS_CSV = ",".join(f"http://127.0.0.1:{p}" for p in VLLM_PORTS)
    KVROUTER_BIN = os.path.abspath(args.kvrouter_bin)
    RESULTS_DIR = os.path.abspath(args.out_dir)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print(f"Detected {NUM_GPUS} GPU(s): {gpu_name} -> {GPU_LABEL}", flush=True)
    procs = launch_vllm_replicas(MODEL, VLLM_PORTS, NUM_GPUS, args.num_gpu_blocks_override)
    summary_buf = io.StringIO()
    try:
        def tee_print(text):
            print(text, flush=True)
            summary_buf.write(text + "\n")

        tee_print(f"# kvrouter Live vLLM GPU Benchmark ({GPU_LABEL})\n")
        tee_print(f"- Model: `{MODEL}`")
        tee_print(f"- Replicas: `{args.replicas}` (`--num-gpu-blocks-override {args.num_gpu_blocks_override}`)\n")

        buf = io.StringIO()
        with redirect_stdout(buf):
            scenario_a_rows = []
            for strat in POLICIES:
                res = await run_policy(
                    strategy=strat,
                    scenario="A",
                    n_reqs=240,
                    concurrency=12,
                    seed=42,
                    kv_threshold=0.90,
                    bounded_load=1.25,
                )
                scenario_a_rows.append(res)
                print(f"[Scenario A | {strat}] KV hit={res['kv_hit_pct']:.1f}% | Pred={res['pred_match_pct']:.1f}% (Acc {res['pred_accuracy_pct']:.1f}%) | P95={res['p95_ms']:.1f}ms | Spill={res['spillovers']}")

            scenario_b_rows = []
            for strat in POLICIES:
                res = await run_policy(
                    strategy=strat,
                    scenario="B",
                    n_reqs=240,
                    concurrency=16,
                    seed=42,
                    kv_threshold=0.90,
                    bounded_load=1.25,
                )
                scenario_b_rows.append(res)
                print(f"[Scenario B | {strat}] KV hit={res['kv_hit_pct']:.1f}% | Pred={res['pred_match_pct']:.1f}% (Acc {res['pred_accuracy_pct']:.1f}%) | P95={res['p95_ms']:.1f}ms | Spill={res['spillovers']}")

            print_markdown_table("Scenario A — Eviction-Heavy Shared-Prefix RAG (48 prompts, Zipf s=1.1, c=12)", scenario_a_rows)
            print_markdown_table("Scenario B — 70% Hot-Prefix Burst (48 prompts, 70% hot #0, c=16)", scenario_b_rows)

            scenarios_out = os.path.join(RESULTS_DIR, "scenarios_ab_t4x2.json")
            with open(scenarios_out, "w") as f:
                json.dump({"scenario_a": scenario_a_rows, "scenario_b": scenario_b_rows}, f, indent=2)
            print(f"\nSaved Scenario A & B results -> {scenarios_out}")
        tee_print(buf.getvalue())

        if not args.skip_sweep:
            buf = io.StringIO()
            with redirect_stdout(buf):
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt

                CONCURRENCIES = [4, 8, 12, 16, 24, 32]
                SEEDS = [1, 2, 3]
                SWEEP_REQS = 144

                sweep_raw = []
                for c in CONCURRENCIES:
                    for seed in SEEDS:
                        for strat in POLICIES:
                            res = await run_policy(
                                strategy=strat,
                                scenario="A",
                                n_reqs=SWEEP_REQS,
                                concurrency=c,
                                seed=seed,
                                kv_threshold=0.90,
                                bounded_load=1.25,
                            )
                            sweep_raw.append(res)
                            print(f"[c={c:2d} seed={seed} | {strat:17s}] P95={res['p95_ms']:6.1f}ms | KV={res['kv_hit_pct']:5.1f}% | RPS={res['rps']:5.1f} | Spill={res['spillovers']}")

                # Aggregate mean / min / max P95 TTFT per (policy, concurrency)
                sweep_summary = {strat: [] for strat in POLICIES}
                for strat in POLICIES:
                    for c in CONCURRENCIES:
                        pts = [r for r in sweep_raw if r["policy"] == strat and r["concurrency"] == c]
                        p95s = [r["p95_ms"] for r in pts]
                        kvs = [r["kv_hit_pct"] for r in pts]
                        rpss = [r["rps"] for r in pts]
                        sweep_summary[strat].append({
                            "concurrency": c,
                            "p95_mean_ms": round(sum(p95s) / len(p95s), 2),
                            "p95_min_ms": round(min(p95s), 2),
                            "p95_max_ms": round(max(p95s), 2),
                            "kv_hit_mean_pct": round(sum(kvs) / len(kvs), 2),
                            "rps_mean": round(sum(rpss) / len(rpss), 2),
                        })

                sweep_json_path = os.path.join(RESULTS_DIR, "concurrency_sweep.json")
                with open(sweep_json_path, "w") as f:
                    json.dump({
                        "config": {
                            "model": MODEL,
                            "gpus": GPU_LABEL,
                            "num_gpu_blocks_override": 1500,
                            "n_prompts": 48,
                            "zipf_s": 1.1,
                            "n_reqs_per_run": SWEEP_REQS,
                            "concurrencies": CONCURRENCIES,
                            "seeds": SEEDS,
                        },
                        "summary": sweep_summary,
                        "raw": sweep_raw,
                    }, f, indent=2)
                print(f"\nSaved concurrency sweep JSON -> {sweep_json_path}")

                # Print concise Markdown table of P95 TTFT mean [min, max]
                print("\n### 3-Seed Concurrency Sweep — P95 TTFT (ms, mean [min–max])\n")
                header = "| Concurrency | " + " | ".join(f"`{p}`" for p in POLICIES) + " |"
                sep = "| ---: | " + " | ".join("---:" for _ in POLICIES) + " |"
                print(header)
                print(sep)
                for idx, c in enumerate(CONCURRENCIES):
                    cols = []
                    for strat in POLICIES:
                        s = sweep_summary[strat][idx]
                        cols.append(f"{s['p95_mean_ms']:.1f} [{s['p95_min_ms']:.1f}–{s['p95_max_ms']:.1f}]")
                    print(f"| {c} | " + " | ".join(cols) + " |")

                # Publication-ready P95 TTFT vs. Concurrency plot with 3-seed min-max error bands
                plt.rcParams.update({
                    "figure.facecolor": "#0f172a",
                    "axes.facecolor": "#1e293b",
                    "axes.edgecolor": "#475569",
                    "axes.labelcolor": "#f8fafc",
                    "xtick.color": "#cbd5e1",
                    "ytick.color": "#cbd5e1",
                    "text.color": "#f8fafc",
                    "grid.color": "#334155",
                    "grid.linestyle": "--",
                    "grid.alpha": 0.6,
                })

                STYLE_MAP = {
                    "round-robin":       {"color": "#94a3b8", "marker": "s", "ls": "--", "label": "round-robin"},
                    "least-connections": {"color": "#f59e0b", "marker": "^", "ls": "-.", "label": "least-connections"},
                    "prefix-only":       {"color": "#38bdf8", "marker": "o", "ls": "-",  "label": "prefix-only"},
                    "prefix+load":       {"color": "#34d399", "marker": "D", "ls": "-",  "label": "prefix+load (kvrouter)"},
                }

                fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=160)
                for strat in POLICIES:
                    st = STYLE_MAP[strat]
                    xs = [row["concurrency"] for row in sweep_summary[strat]]
                    ys = [row["p95_mean_ms"] for row in sweep_summary[strat]]
                    y_lo = [row["p95_min_ms"] for row in sweep_summary[strat]]
                    y_hi = [row["p95_max_ms"] for row in sweep_summary[strat]]
                    ax.plot(
                        xs, ys,
                        color=st["color"],
                        marker=st["marker"],
                        linestyle=st["ls"],
                        linewidth=2.4 if strat == "prefix+load" else 1.9,
                        markersize=6.5,
                        label=st["label"],
                        zorder=4 if strat == "prefix+load" else 3,
                    )
                    ax.fill_between(xs, y_lo, y_hi, color=st["color"], alpha=0.16, zorder=2)

                ax.set_title(f"P95 TTFT vs. Concurrency — {GPU_LABEL} (vLLM, 3-Seed Min–Max Bands)", fontsize=12.5, fontweight="bold", pad=12)
                ax.set_xlabel("Concurrency (in-flight SSE requests)", fontsize=11)
                ax.set_ylabel("P95 Time to First Token (ms)", fontsize=11)
                ax.set_xticks(CONCURRENCIES)
                ax.grid(True)
                ax.legend(frameon=True, facecolor="#0f172a", edgecolor="#475569", fontsize=10, loc="upper left")
                plt.tight_layout()

                plot_path = os.path.join(RESULTS_DIR, "p95_ttft_vs_concurrency.png")
                plt.savefig(plot_path, dpi=180, facecolor=fig.get_facecolor())
                print(f"Saved P95 TTFT chart -> {plot_path}")
                plt.close(fig)
            tee_print(buf.getvalue())

        if not args.skip_sensitivity:
            buf = io.StringIO()
            with redirect_stdout(buf):
                KV_THRESHOLDS = [0.80, 0.90, 0.95]
                BOUNDED_LOADS = [1.25, 1.5, 1.8]

                sensitivity_rows = []
                for kv_th in KV_THRESHOLDS:
                    for bl in BOUNDED_LOADS:
                        res = await run_policy(
                            strategy="prefix+load",
                            scenario="B",
                            n_reqs=192,
                            concurrency=16,
                            seed=42,
                            kv_threshold=kv_th,
                            bounded_load=bl,
                        )
                        sensitivity_rows.append(res)
                        print(
                            f"[kvThreshold={kv_th:.2f} | boundedLoad={bl:.2f}] "
                            f"KV={res['kv_hit_pct']:.1f}% | P95={res['p95_ms']:.1f}ms | P99={res['p99_ms']:.1f}ms | "
                            f"RPS={res['rps']:.1f} | Spill={res['spillovers']} | Err={res['errors']}"
                        )

                sens_json_path = os.path.join(RESULTS_DIR, "threshold_sensitivity_t4x2.json")
                with open(sens_json_path, "w") as f:
                    json.dump(sensitivity_rows, f, indent=2)
                print(f"\nSaved sensitivity sweep JSON -> {sens_json_path}")

                print("\n### 3×3 Threshold Sensitivity Sweep (Scenario B — 70% Hot-Prefix Burst, `prefix+load`, c=16)\n")
                print("| `kvThreshold` | `boundedLoad` | Actual vLLM KV Hit % | Pred Match % | Pred Acc % | P50 TTFT | P95 TTFT | P99 TTFT | RPS | Errors | Spillovers |")
                print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
                for r in sensitivity_rows:
                    print(
                        f"| {r['kv_threshold']:.2f} | {r['bounded_load']:.2f} | {r['kv_hit_pct']:.1f}% | "
                        f"{r['pred_match_pct']:.1f}% | {r['pred_accuracy_pct']:.1f}% | {r['p50_ms']:.1f}ms | "
                        f"{r['p95_ms']:.1f}ms | {r['p99_ms']:.1f}ms | {r['rps']:.1f} | {r['errors']} | {r['spillovers']} |"
                    )

                # Compact 3x3 P95 TTFT (ms) / Spillovers matrix
                lookup = {(r["kv_threshold"], r["bounded_load"]): r for r in sensitivity_rows}
                print("\n### 3×3 Matrix — P95 TTFT (Spillovers)\n")
                print("| `kvThreshold` \\ `boundedLoad` | " + " | ".join(f"{bl:.2f}" for bl in BOUNDED_LOADS) + " |")
                print("| ---: | " + " | ".join("---:" for _ in BOUNDED_LOADS) + " |")
                for kv_th in KV_THRESHOLDS:
                    vals = []
                    for bl in BOUNDED_LOADS:
                        r = lookup[(kv_th, bl)]
                        vals.append(f"{r['p95_ms']:.1f}ms ({r['spillovers']})")
                    print(f"| {kv_th:.2f} | " + " | ".join(vals) + " |")
            tee_print(buf.getvalue())

        summary_path = os.path.join(RESULTS_DIR, "summary.md")
        with open(summary_path, "w") as f:
            f.write(summary_buf.getvalue())
        print(f"Wrote Markdown summary -> {summary_path}", flush=True)
    finally:
        stop_vllm_replicas(procs)


def main():
    p = argparse.ArgumentParser(description="Run kvrouter live vLLM GPU benchmark suite")
    p.add_argument("--replicas", type=int, default=2, help="Number of vLLM replicas (default: 2)")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="HuggingFace model ID")
    p.add_argument("--num-gpu-blocks-override", type=int, default=1500, help="KV cache block cap per replica")
    p.add_argument("--kvrouter-bin", default="bin/kvrouter", help="Path to compiled kvrouter binary")
    p.add_argument("--out-dir", default="results", help="Output directory for JSON, PNG, and summary.md")
    p.add_argument("--skip-sweep", action="store_true", help="Skip 3-seed concurrency sweep")
    p.add_argument("--skip-sensitivity", action="store_true", help="Skip 3x3 threshold sensitivity sweep")
    args = p.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
