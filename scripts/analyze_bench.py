#!/usr/bin/env python3
"""Paired per-seed analysis of scripts/paired_bench.py output.

    uv run --with numpy --with scipy python scripts/analyze_bench.py <results-dir> [--rate R] [--concurrency C]

For each comparison (policy X vs. Y within a scenario) the effect is computed per seed on the
identical seeded workload (paired). Ratio metrics use log(X/Y) and are reported as % change;
percentage metrics are reported as a difference in percentage points. Inference is at the seed
level, because seeds (not requests) are the independent replicates:
  - p (t): paired one-sample t-test of the per-seed effects against 0 (Holm-corrected for the
    pre-registered primaries); the 95% CI is the matching t-interval.
  - p (sign-flip): exact permutation test over all 2^n sign patterns; with n seeds it cannot go
    below 2/2^n, so it is reported as a distribution-free robustness check.
(An earlier hierarchical percentile bootstrap was replaced: with 5 seeds it gave 11-17% false
positives at nominal 5% in simulation.) Writes summary.json and summary.md into the results dir.
"""
import argparse
import glob
import gzip
import json
import math
import os

import itertools
import sys

import numpy as np
from scipy import stats as sstats

# name -> (kind, source); kind "ratio" => % change, "diff" => pp difference.
METRICS = {
    "ttft_p50": ("ratio", "req"), "ttft_p95": ("ratio", "req"), "ttft_p99": ("ratio", "req"),
    "ttft_mean": ("ratio", "req"), "ttft_under_2s": ("diff", "req"),
    "kv_hit_tokens": ("diff", "req"), "prefill_per_req": ("ratio", "req"),
    "rps_steady": ("ratio", "run"), "kv_hit_counters": ("diff", "run"),
}
PRIMARY = [
    ("B", "ttft_p95", "prefix+load", "round-robin"),
    ("B", "ttft_p95", "prefix+load", "prefix-only"),
    ("B", "rps_steady", "prefix+load", "round-robin"),
    ("A", "kv_hit_tokens", "prefix+load", "round-robin"),
    ("B", "kv_hit_tokens", "prefix+load", "round-robin"),
    ("A", "prefill_per_req", "prefix+load", "round-robin"),
    ("B", "prefill_per_req", "prefix+load", "round-robin"),
    ("A", "ttft_p95", "prefix+load", "round-robin"),
]
POLICIES = ["least-connections", "round-robin", "prefix-only", "prefix+load"]


def load(root, rate=None, concurrency=None):
    runs = {}
    for path in glob.glob(os.path.join(root, "**", "runs", "*.json"), recursive=True):
        s = json.load(open(path))["summary"]
        if rate is not None and float(s.get("rate", 0.0)) != rate:
            continue
        if concurrency is not None and int(s["concurrency"]) != concurrency:
            continue
        raw_path = os.path.join(os.path.dirname(os.path.dirname(path)), "raw", os.path.basename(path)[:-5] + ".jsonl")
        if os.path.exists(raw_path):
            recs = [json.loads(l) for l in open(raw_path)]
        elif os.path.exists(raw_path + ".gz"):
            with gzip.open(raw_path + ".gz", "rt") as fh:
                recs = [json.loads(l) for l in fh]
        else:
            recs = []
        ok = [r for r in recs if r["idx"] >= s["warmup"] and r["status"] == "ok"]
        tok = [r for r in ok if r.get("prompt_tokens") is not None and r.get("cached_tokens") is not None]
        key = (s["scenario"], s["policy"], s["seed"])
        if key in runs:
            raise SystemExit(f"duplicate run {key} under {root} ({path}); pass --rate/--concurrency or a narrower dir")
        runs[key] = {
            "summary": s,
            "ttft": np.array([r["ttft_ms"] for r in ok], dtype=float),
            "prompt": np.array([r["prompt_tokens"] for r in tok], dtype=float) if tok else None,
            "cached": np.array([r["cached_tokens"] for r in tok], dtype=float) if tok else None,
            "prompt_by_idx": {r["prompt_idx"]: r["prompt_tokens"] for r in tok},
        }
    return runs


def stat(run, metric, idx=None):
    """Metric on the run (idx=None) or on B bootstrap resamples (idx: (B, n) index matrix)."""
    t = run["ttft"]
    if metric.startswith("ttft"):
        x = t if idx is None else t[idx]
        ax = None if idx is None else 1
        if metric == "ttft_mean":
            return x.mean(axis=ax)
        if metric == "ttft_under_2s":
            return 100.0 * (x < 2000).mean(axis=ax)
        q = {"ttft_p50": 50, "ttft_p95": 95, "ttft_p99": 99}[metric]
        return np.percentile(x, q, axis=ax, method="inverted_cdf")
    if metric in ("kv_hit_tokens", "prefill_per_req"):
        p, c = run["prompt"], run["cached"]
        if p is None:
            return None
        if idx is not None:
            p, c = p[idx], c[idx]
        ax = None if idx is None else 1
        if metric == "kv_hit_tokens":
            return 100.0 * c.sum(axis=ax) / p.sum(axis=ax)
        return (p - c).mean(axis=ax)
    s = run["summary"]
    return {"rps_steady": s.get("rps_steady"), "kv_hit_counters": s.get("kv_hit_pct_counters")}[metric]


def effect(kind, x, y):
    return np.log(x / y) if kind == "ratio" else x - y


def compare(runs, scenario, metric, px, py):
    kind, _ = METRICS[metric]
    seeds = sorted({k[2] for k in runs if k[0] == scenario and k[1] == px} &
                   {k[2] for k in runs if k[0] == scenario and k[1] == py})
    if len(seeds) < 2:
        return None
    eff = []
    for sd in seeds:
        x0, y0 = stat(runs[(scenario, px, sd)], metric), stat(runs[(scenario, py, sd)], metric)
        if x0 is None or y0 is None:
            return None
        eff.append(float(effect(kind, x0, y0)))
    e = np.array(eff)
    n, mean = len(e), float(e.mean())
    sd_ = float(e.std(ddof=1))
    if sd_ == 0:
        p_t = 0.0 if mean != 0 else 1.0
        lo = hi = mean
    else:
        se = sd_ / math.sqrt(n)
        p_t = float(2 * sstats.t.sf(abs(mean) / se, n - 1))
        half = float(sstats.t.ppf(0.975, n - 1)) * se
        lo, hi = mean - half, mean + half
    flips = np.array(list(itertools.product([1, -1], repeat=n)))
    null = np.abs((flips * e).mean(axis=1))
    p_sf = float((null >= abs(mean) - 1e-12).mean())
    conv = (lambda v: 100.0 * (math.exp(v) - 1)) if kind == "ratio" else (lambda v: v)
    return {"scenario": scenario, "metric": metric, "x": px, "y": py, "kind": kind, "seeds": seeds,
            "estimate": conv(mean), "ci_lo": conv(lo), "ci_hi": conv(hi), "p": p_t, "p_signflip": p_sf,
            "same_sign": int(max((e > 0).sum(), (e < 0).sum())),
            "per_seed": [conv(v) for v in eff]}


def holm(results):
    order = sorted(range(len(results)), key=lambda i: results[i]["p"])
    m, running = len(results), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * results[i]["p"]))
        results[i]["p_holm"] = running
        results[i]["significant"] = running < 0.05


def policy_table(runs, scenario):
    rows = []
    for pol in POLICIES:
        ss = [v["summary"] for k, v in sorted(runs.items()) if k[0] == scenario and k[1] == pol]
        if not ss:
            continue

        def agg(key):
            vals = [s[key] for s in ss if s.get(key) is not None]
            return (float(np.mean(vals)), float(min(vals)), float(max(vals))) if vals else None

        pre = [sum(x or 0 for x in s.get("replica_preemptions", [])) for s in ss]
        split = np.array([[r or 0 for r in s["replica_requests"]] for s in ss], dtype=float)
        rows.append({"policy": pol, "n_seeds": len(ss),
                     **{k: agg(k) for k in ("ttft_p50_ms", "ttft_p95_ms", "ttft_p99_ms", "ttft_under_2s_pct",
                                            "rps_steady", "kv_hit_pct_tokens", "kv_hit_pct_counters",
                                            "pred_err_pp", "spillovers", "errors", "peak_waiting")},
                     "preemptions_mean": float(np.mean(pre)),
                     "replica_share_pct": (100 * split.sum(0) / split.sum()).round(1).tolist() if split.sum() else None})
    return rows


def fmt(v, unit="", nd=1):
    return "—" if v is None else f"{v[0]:.{nd}f}{unit} `[{v[1]:.{nd}f}–{v[2]:.{nd}f}]`"


def fmt_cmp(r):
    u = "%" if r["kind"] == "ratio" else " pp"
    sig = "**yes**" if r.get("significant") else ("no" if "significant" in r else "—")
    ph = f"{r['p_holm']:.4f}" if "p_holm" in r else "—"
    return (f"| {r['scenario']} | `{r['metric']}` | `{r['x']}` vs `{r['y']}` | {r['estimate']:+.1f}{u} | "
            f"[{r['ci_lo']:+.1f}, {r['ci_hi']:+.1f}]{u} | {r['same_sign']}/{len(r['seeds'])} | "
            f"{r['p']:.4f} | {ph} | {r['p_signflip']:.4f} | {sig} |")


def check_prompt_lengths(runs):
    """The same prompt_idx must tokenize to the same length across policies within a seed."""
    bad, groups = [], {}
    for (sc, pol, sd), v in runs.items():
        groups.setdefault((sc, sd), []).append((pol, v["prompt_by_idx"]))
    for (sc, sd), lst in groups.items():
        common = set.intersection(*(set(d) for _, d in lst))
        for idx in sorted(common):
            lens = {pol: d[idx] for pol, d in lst}
            if len(set(lens.values())) > 1:
                bad.append((sc, sd, idx, lens))
                break
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--rate", type=float, default=None)
    ap.add_argument("--concurrency", type=int, default=None)
    a = ap.parse_args()
    runs = load(a.root, a.rate, a.concurrency)
    if not runs:
        raise SystemExit(f"no runs under {a.root}")
    scenarios = sorted({k[0] for k in runs})

    primary, missing = [], []
    for c in PRIMARY:
        if c[0] not in scenarios:
            continue
        r = compare(runs, *c)
        if r:
            primary.append(r)
        else:
            missing.append(c)
    holm(primary)
    len_issues = check_prompt_lengths(runs)
    err_runs = [(k, v["summary"]["errors"]) for k, v in sorted(runs.items()) if v["summary"]["errors"]]
    for k, n in err_runs:
        print(f"WARNING: run {k} had {n} failed requests (excluded from latency percentiles)", file=sys.stderr)
    for m in missing:
        print(f"WARNING: primary comparison missing (no data): {m}", file=sys.stderr)
    for b in len_issues:
        print(f"WARNING: prompt length differs across policies: {b}", file=sys.stderr)
    prim_keys = {(r["scenario"], r["metric"], r["x"], r["y"]) for r in primary}
    explore = []
    for sc in scenarios:
        for other in POLICIES:
            if other == "prefix+load":
                continue
            for m in METRICS:
                if (sc, m, "prefix+load", other) in prim_keys:
                    continue
                r = compare(runs, sc, m, "prefix+load", other)
                if r:
                    explore.append(r)

    tables = {sc: policy_table(runs, sc) for sc in scenarios}
    out = {"root": a.root, "policies": tables, "primary": primary, "missing_primary": missing,
           "prompt_length_issues": [str(b) for b in len_issues], "exploratory": explore}
    json.dump(out, open(os.path.join(a.root, "summary.json"), "w"), indent=1)

    any_s = next(iter(runs.values()))["summary"]
    md = [f"# Paired benchmark summary\n",
          f"- Model `{any_s['model']}`, {any_s['replicas']} replicas, concurrency {any_s['concurrency']}, "
          f"{any_s['n_reqs']} requests/run ({any_s['warmup']} warmup excluded), "
          f"seeds {sorted({k[2] for k in runs})}; inference on per-seed paired effects (t-test + exact sign-flip)\n"]
    for sc in scenarios:
        md += [f"\n## Scenario {sc} — mean `[min–max]` across seeds\n",
               "| Policy | P50 TTFT | P95 TTFT | P99 TTFT | TTFT < 2s | Steady req/s | KV hit (tokens) | KV hit (counters) | Pred err | Spillovers | Errors | Preemptions | Replica share % |",
               "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
        for r in tables[sc]:
            md.append(f"| `{r['policy']}` | {fmt(r['ttft_p50_ms'], 'ms', 0)} | {fmt(r['ttft_p95_ms'], 'ms', 0)} | "
                      f"{fmt(r['ttft_p99_ms'], 'ms', 0)} | {fmt(r['ttft_under_2s_pct'], '%')} | {fmt(r['rps_steady'], '', 2)} | "
                      f"{fmt(r['kv_hit_pct_tokens'], '%')} | {fmt(r['kv_hit_pct_counters'], '%')} | {fmt(r['pred_err_pp'], ' pp')} | "
                      f"{fmt(r['spillovers'], '', 1)} | {fmt(r['errors'], '', 1)} | {r['preemptions_mean']:.1f} | {r['replica_share_pct']} |")
    hdr = ["| Scen. | Metric | Comparison | Effect | 95% CI (t) | Same sign | p (t) | p (t, Holm) | p (sign-flip) | Significant |",
           "| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |"]
    md += ["\n## Pre-registered primary comparisons (Holm-corrected)\n", *hdr, *map(fmt_cmp, primary)]
    md += ["", "_Notes: p (sign-flip) is a robustness check only; with n seeds it cannot go below 2/2^n. "
           "`prefill_per_req` = uncached prompt tokens at first admission (vLLM excludes post-preemption "
           "re-prefill). Router prediction error has a ~1-3 pp structural offset (256-byte chunks vs. 16-token "
           "blocks); it is not a between-policy bias._"]
    if err_runs:
        md += ["", f"**WARNING: runs with failed requests (excluded from latency):** {err_runs}"]
    if missing:
        md += ["", "**Missing primary comparisons (no data):** " + ", ".join(map(str, missing))]
    if len_issues:
        md += ["", f"**WARNING: prompt lengths differ across policies:** {len_issues[:3]}"]
    md += ["\n## Exploratory comparisons (uncorrected)\n", *hdr, *map(fmt_cmp, explore)]
    open(os.path.join(a.root, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
