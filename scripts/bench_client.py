#!/usr/bin/env python3
"""Streaming OpenAI-compatible load client used by scripts/bench_real.sh.

Sends a shared-system-prompt workload (a handful of long system prompts, many short
unique user turns) to /v1/chat/completions with stream=true and measures, per request:

  * TTFT   - time to the first SSE frame carrying non-empty generated text
  * e2e    - time to the terminal frame ([DONE] / EOF)
  * tokens - usage.completion_tokens (falls back to counting content frames)
  * decode - (tokens-1) / (e2e - TTFT), the steady-state decode rate
  * cache  - llama-server `timings.cache_n` / `usage.prompt_tokens` when reported

Modes:
  bench_client.py run    --url URL --label L --out FILE [...]   run one workload, append a JSON line
  bench_client.py report FILE                                  pretty-print all JSON lines as a table

Stdlib only; no third-party dependencies.
"""
import argparse
import concurrent.futures as cf
import http.client
import json
import random
import statistics
import sys
import time
import urllib.parse

WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
         "november oscar papa quebec romeo sierra tango uniform victor whiskey xray "
         "yankee zulu cache prefix router replica token context window attention").split()


def make_prefix(rng_seed, idx, nbytes):
    rng = random.Random(f"{rng_seed}:{idx}")
    parts = [f"You are assistant persona #{idx} (run {rng_seed}). Follow these rules strictly. "]
    size = len(parts[0])
    while size < nbytes:
        w = " ".join(rng.choice(WORDS) for _ in range(12)) + ". "
        parts.append(w)
        size += len(w)
    return "".join(parts)


def pct(xs, p):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def one_request(base, model, system, user, max_tokens, timeout):
    u = urllib.parse.urlparse(base)
    body = json.dumps({
        "model": model, "stream": True, "stream_options": {"include_usage": True},
        "max_tokens": max_tokens, "temperature": 0, "cache_prompt": True,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    })
    res = {"ok": False, "ttft": None, "e2e": None, "tokens": 0, "decode": None,
           "prompt_tokens": 0, "cache_n": 0, "replica": "-", "err": ""}
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    t0 = time.perf_counter()
    try:
        conn.request("POST", "/v1/chat/completions", body,
                     {"Content-Type": "application/json", "Accept": "text/event-stream"})
        resp = conn.getresponse()
        res["replica"] = resp.getheader("X-KVRouter-Replica") or "-"
        if resp.status != 200:
            res["err"] = f"http {resp.status}: {resp.read(200)!r}"
            return res
        content_frames, t_first = 0, None
        while True:
            line = resp.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            try:
                ev = json.loads(payload)
            except ValueError:
                res["err"] = f"bad json frame: {payload[:80]!r}"
                return res
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                text = d.get("content") or d.get("reasoning_content") or ch.get("text")
                if text:
                    content_frames += 1
                    if t_first is None:
                        t_first = time.perf_counter()
            usage = ev.get("usage")
            if usage:
                res["tokens"] = usage.get("completion_tokens", 0)
                res["prompt_tokens"] = usage.get("prompt_tokens", 0)
            timings = ev.get("timings")
            if timings:
                res["cache_n"] = timings.get("cache_n", 0)
        t_end = time.perf_counter()
        if t_first is None:
            res["err"] = "no content frames"
            return res
        if not res["tokens"]:
            res["tokens"] = content_frames
        res["ttft"], res["e2e"] = t_first - t0, t_end - t0
        if res["tokens"] > 1 and t_end > t_first:
            res["decode"] = (res["tokens"] - 1) / (t_end - t_first)
        res["ok"] = True
        return res
    except Exception as exc:  # noqa: BLE001 - report any transport failure per-request
        res["err"] = f"{type(exc).__name__}: {exc}"
        return res
    finally:
        conn.close()


def cmd_run(a):
    prefixes = [make_prefix(a.salt, i, a.prefix_bytes) for i in range(a.prefixes)]
    rng = random.Random(a.seed)
    # Zipf-ish popularity over prefixes so some are hot, as in agent/RAG traffic.
    weights = [1.0 / (i + 1) ** 1.2 for i in range(a.prefixes)]
    jobs = []
    for n in range(a.requests):
        k = rng.choices(range(a.prefixes), weights)[0]
        jobs.append((prefixes[k], f"Question {n}-{rng.randrange(10**6)}: reply with one short sentence."))

    # Warm-up: one request per prefix is NOT sent: cold-start behaviour is part of what we measure.
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        results = list(ex.map(lambda j: one_request(a.url, a.model, j[0], j[1], a.max_tokens, a.timeout), jobs))
    wall = time.perf_counter() - t0

    ok = [r for r in results if r["ok"]]
    errs = [r for r in results if not r["ok"]]
    ttfts = [r["ttft"] for r in ok]
    total_tokens = sum(r["tokens"] for r in ok)
    prompt_tokens = sum(r["prompt_tokens"] for r in ok)
    cache_n = sum(r["cache_n"] for r in ok)
    replicas = {}
    for r in ok:
        replicas[r["replica"]] = replicas.get(r["replica"], 0) + 1
    row = {
        "label": a.label, "requests": a.requests, "ok": len(ok), "errors": len(errs),
        "concurrency": a.concurrency, "wall_s": wall,
        "ttft_mean_ms": 1000 * statistics.fmean(ttfts) if ttfts else float("nan"),
        "ttft_p50_ms": 1000 * pct(ttfts, 50), "ttft_p95_ms": 1000 * pct(ttfts, 95),
        "e2e_p95_ms": 1000 * pct([r["e2e"] for r in ok], 95),
        "agg_tok_s": total_tokens / wall if wall > 0 else float("nan"),
        "decode_tok_s_mean": statistics.fmean([r["decode"] for r in ok if r["decode"]] or [float("nan")]),
        "completion_tokens": total_tokens, "prompt_tokens": prompt_tokens,
        "cache_hit_ratio": (cache_n / prompt_tokens) if (prompt_tokens and cache_n) else None,
        "replicas": replicas, "first_error": errs[0]["err"] if errs else "",
    }
    with open(a.out, "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(f"[{a.label}] ok={len(ok)}/{a.requests} ttft_p50={row['ttft_p50_ms']:.0f}ms "
          f"ttft_p95={row['ttft_p95_ms']:.0f}ms agg={row['agg_tok_s']:.1f} tok/s", file=sys.stderr)
    return 0 if ok else 1


def cmd_report(a):
    rows = [json.loads(l) for l in open(a.file) if l.strip()]
    hdr = ("strategy", "ok/req", "TTFT mean", "TTFT p50", "TTFT p95", "e2e p95", "agg tok/s", "decode tok/s", "cache hit", "replica spread")
    out = [hdr]
    for r in rows:
        ch = "n/a" if r["cache_hit_ratio"] is None else f"{100 * r['cache_hit_ratio']:.1f}%"
        spread = ",".join(f"{k}:{v}" for k, v in sorted(r["replicas"].items()))
        out.append((r["label"], f"{r['ok']}/{r['requests']}", f"{r['ttft_mean_ms']:.0f} ms", f"{r['ttft_p50_ms']:.0f} ms",
                    f"{r['ttft_p95_ms']:.0f} ms", f"{r['e2e_p95_ms']:.0f} ms", f"{r['agg_tok_s']:.1f}",
                    f"{r['decode_tok_s_mean']:.1f}", ch, spread))
    widths = [max(len(str(row[i])) for row in out) for i in range(len(hdr))]
    for n, row in enumerate(out):
        print("  ".join(str(c).ljust(widths[i]) for i, c in enumerate(row)))
        if n == 0:
            print("  ".join("-" * w for w in widths))
    for r in rows:
        if r["first_error"]:
            print(f"! {r['label']}: {r['errors']} failed; first error: {r['first_error']}")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", required=True)
    r.add_argument("--label", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--model", default="local")
    r.add_argument("--requests", type=int, default=48)
    r.add_argument("--concurrency", type=int, default=4)
    r.add_argument("--prefixes", type=int, default=4)
    r.add_argument("--prefix-bytes", type=int, default=3000)
    r.add_argument("--max-tokens", type=int, default=48)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--salt", default="0", help="changes prefix text so earlier runs cannot warm later ones")
    r.add_argument("--timeout", type=float, default=300)
    r.set_defaults(fn=cmd_run)
    q = sub.add_parser("report")
    q.add_argument("file")
    q.set_defaults(fn=cmd_report)
    a = p.parse_args()
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
