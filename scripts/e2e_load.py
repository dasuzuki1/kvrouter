#!/usr/bin/env python3
"""Load phases against kvrouter while watching KEDA scale the backends (stdlib only).

    python3 scripts/e2e_load.py --url http://127.0.0.1:18080 --phases 24:150,0:120

Every --interval seconds it prints: request rate, errors, latency p95, the backend
Deployment's ready replicas (kubectl) and the backends kvrouter is routing to
(/api/stats). It then checks that:
  1. the Deployment scaled out under load and back in when idle,
  2. kvrouter's live backend set tracked the ready pods (EndpointSlice discovery),
  3. the error rate stayed under --max-error-pct, including across scale-in.
"""
import argparse
import json
import random
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:18080")
    p.add_argument("--phases", default="24:150,0:120", help="concurrency:seconds,...")
    p.add_argument("--namespace", default="inference")
    p.add_argument("--deployment", default="vllm-inference")
    p.add_argument("--prompts", type=int, default=24)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--interval", type=float, default=5.0)
    p.add_argument("--min-peak", type=int, default=3, help="required peak ready replicas")
    p.add_argument("--max-error-pct", type=float, default=1.0)
    p.add_argument("--out", default="")
    return p.parse_args()


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.ok = self.err = 0
        self.lat = []
        self.errors = {}

    def add(self, ok, ms, why=""):
        with self.lock:
            if ok:
                self.ok += 1
                self.lat.append(ms)
            else:
                self.err += 1
                self.errors[why] = self.errors.get(why, 0) + 1

    def drain(self):
        with self.lock:
            out = (self.ok, self.err, self.lat, dict(self.errors))
            self.ok = self.err = 0
            self.lat = []
            self.errors = {}
            return out


def worker(args, prompts, stop, stats):
    rng = random.Random()
    url = args.url + "/v1/completions"
    while not stop.is_set():
        body = json.dumps({
            "model": "mock",
            "prompt": rng.choice(prompts) + f" Question {rng.randrange(10**6)}?",
            "max_tokens": args.max_tokens,
        }).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        t = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                r.read()
                stats.add(r.status == 200, (time.monotonic() - t) * 1000, f"http {r.status}")
        except urllib.error.HTTPError as e:
            stats.add(False, 0, f"http {e.code}")
        except Exception as e:  # noqa: BLE001 - any transport failure counts as an error
            stats.add(False, 0, type(e).__name__)


def ready_replicas(args):
    try:
        out = subprocess.run(
            ["kubectl", "-n", args.namespace, "get", "deploy", args.deployment,
             "-o", "jsonpath={.status.readyReplicas}"],
            capture_output=True, text=True, timeout=10).stdout.strip()
        return int(out or 0)
    except Exception:  # noqa: BLE001
        return -1


def router_backends(args):
    try:
        with urllib.request.urlopen(args.url + "/api/stats", timeout=5) as r:
            stats = json.load(r)
        reps = stats.get("replicas") or []
        return sorted(x["id"] for x in reps if x.get("healthy") and not x.get("draining"))
    except Exception:  # noqa: BLE001
        return None


def pct(xs, q):
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q / 100 * len(xs)))]


def main():
    args = parse_args()
    phases = [tuple(int(v) for v in ph.split(":")) for ph in args.phases.split(",")]
    rng = random.Random(7)
    words = "the of to and a in is it you that he was for on are with as I his they be at one have this".split()
    prompts = [f"[doc {i}] " + " ".join(rng.choice(words) for _ in range(400)) for i in range(args.prompts)]

    stats = Stats()
    timeline = []
    t0 = time.monotonic()
    total_ok = total_err = 0
    all_errors = {}
    print(f"{'t':>5} {'conc':>4} {'rps':>6} {'err':>4} {'p95ms':>6} {'ready':>5} {'router':>6}  backends", flush=True)

    for conc, secs in phases:
        stop = threading.Event()
        threads = [threading.Thread(target=worker, args=(args, prompts, stop, stats), daemon=True)
                   for _ in range(conc)]
        for th in threads:
            th.start()
        end = time.monotonic() + secs
        while time.monotonic() < end:
            time.sleep(min(args.interval, max(0.0, end - time.monotonic())))
            ok, err, lat, errs = stats.drain()
            total_ok += ok
            total_err += err
            for k, v in errs.items():
                all_errors[k] = all_errors.get(k, 0) + v
            ready = ready_replicas(args)
            backends = router_backends(args)
            row = dict(t=round(time.monotonic() - t0, 1), conc=conc, rps=round(ok / args.interval, 2),
                       errors=err, p95_ms=round(pct(lat, 95)), ready=ready,
                       router=len(backends) if backends is not None else -1, backends=backends)
            timeline.append(row)
            print(f"{row['t']:>5.0f} {conc:>4} {row['rps']:>6.1f} {err:>4} {row['p95_ms']:>6} "
                  f"{ready:>5} {row['router']:>6}  {','.join(b[-5:] for b in backends or [])}", flush=True)
        stop.set()
        for th in threads:
            th.join(timeout=65)

    total = total_ok + total_err
    err_pct = 100 * total_err / total if total else 0.0
    peak = max(r["ready"] for r in timeline)
    final_ready = timeline[-1]["ready"]
    # Discovery lag: the router's set may trail kubectl by a scrape/watch tick, so
    # require agreement on most samples rather than every one.
    agree = sum(1 for r in timeline if r["router"] == r["ready"]) / len(timeline)
    checks = {
        f"scaled out to >= {args.min_peak} (peak {peak})": peak >= args.min_peak,
        f"scaled back in (final {final_ready} < peak {peak})": final_ready < peak,
        f"router tracked ready pods on {agree:.0%} of samples (>= 80%)": agree >= 0.8,
        f"error rate {err_pct:.2f}% <= {args.max_error_pct}% ({total_err}/{total})": err_pct <= args.max_error_pct,
    }
    print("\nerrors by kind:", all_errors or "none")
    for name, ok in checks.items():
        print(("PASS " if ok else "FAIL ") + name)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(dict(phases=phases, timeline=timeline, total_ok=total_ok, total_err=total_err,
                           errors=all_errors, checks=checks), f, indent=1)
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
