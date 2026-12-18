"""Run the paired kvrouter benchmark on Modal: one container per seed, 4 isolated L4 GPUs each.

    modal run scripts/modal_bench.py --smoke                 # ~5 min, 1 seed, 2 policies, 200 reqs
    modal run --detach scripts/modal_bench.py                # seeds 1-5, Scenarios A+B, 4 policies
    modal volume get kvrouter-results <tag> benchmarks/results/l4x4/

Results land on the `kvrouter-results` Volume under <tag>/seed<N>/ and are committed after every run,
so a crash or timeout loses at most the run in progress.
"""
import os
import subprocess
import time

import modal

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_BIN = os.path.join(REPO, "bin", "kvrouter-linux-amd64")

if modal.is_local():
    # kvrouter is zero-dependency Go: cross-compile here instead of paying for a Go toolchain in the image.
    subprocess.run(
        ["go", "build", "-trimpath", "-o", LOCAL_BIN, "./cmd/kvrouter"],
        cwd=REPO, check=True, env={**os.environ, "GOOS": "linux", "GOARCH": "amd64", "CGO_ENABLED": "0"},
    )

GPU = os.environ.get("KVBENCH_GPU", "L4:4")
VLLM_VERSION = "0.35.0"  # same version the 2x T4 Kaggle run used at 54283c3

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "httpx", "aiohttp", "huggingface_hub")
    .env({"HF_HOME": "/hf", "VLLM_NO_USAGE_STATS": "1"})
    .add_local_file(LOCAL_BIN, "/root/bin/kvrouter", copy=True)
    .run_commands("chmod +x /root/bin/kvrouter")
    .add_local_file(os.path.join(REPO, "scripts", "run_vllm_bench.py"), "/root/scripts/run_vllm_bench.py")
    .add_local_file(os.path.join(REPO, "scripts", "paired_bench.py"), "/root/scripts/paired_bench.py")
)

app = modal.App("kvrouter-bench", image=image)
hf_vol = modal.Volume.from_name("kvrouter-hf-cache", create_if_missing=True)
results_vol = modal.Volume.from_name("kvrouter-results", create_if_missing=True)


CPU = float(os.environ.get("KVBENCH_CPU", "12"))


@app.function(gpu=GPU, cpu=CPU, memory=32768, timeout=45 * 60,
              volumes={"/hf": hf_vol, "/results": results_vol})
def run_seed(seed: int, cfg: dict) -> list:
    import asyncio
    import sys

    sys.path.insert(0, "/root/scripts")
    from huggingface_hub import snapshot_download

    import paired_bench

    snapshot_download(cfg["model"], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"])
    hf_vol.commit()

    out_dir = f"/results/{cfg['tag']}/seed{seed}"
    argv = [
        "--replicas", str(cfg["replicas"]), "--model", cfg["model"],
        "--kvrouter-bin", "/root/bin/kvrouter", "--out-dir", out_dir,
        "--scenarios", cfg["scenarios"], "--policies", cfg["policies"], "--seeds", str(seed),
        "--n-reqs", str(cfg["n_reqs"]), "--warmup-reqs", str(cfg["warmup"]),
        "--concurrency", str(cfg["concurrency"]), "--n-prompts", str(cfg["n_prompts"]),
        "--rates", cfg["rates"], "--max-tokens", str(cfg["max_tokens"]),
    ] + (["--min-tokens", str(cfg["min_tokens"])] if cfg["min_tokens"] else [])
    args = paired_bench.parse_args(argv)
    t = time.time()
    res = asyncio.run(paired_bench.main_async(args, on_run_done=results_vol.commit))
    results_vol.commit()
    print(f"seed {seed} done in {time.time() - t:.0f}s", flush=True)
    return res


@app.local_entrypoint()
def main(smoke: bool = False, seeds: str = "1,2,3,4,5", scenarios: str = "A,B",
         policies: str = "least-connections,round-robin,prefix-only,prefix+load",
         n_reqs: int = 1000, warmup: int = 100, concurrency: int = 32, replicas: int = 4,
         model: str = "Qwen/Qwen2.5-3B-Instruct", n_prompts: int = 96, rates: str = "0",
         min_tokens: int = 0, max_tokens: int = 24, tag: str = ""):
    if smoke:
        seeds, scenarios, policies, n_reqs, warmup = "1", "B", "round-robin,prefix+load", 200, 20
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    tag = tag or f"{'smoke' if smoke else 'l4x4'}_{sha}_c{concurrency}_p{n_prompts}_{time.strftime('%Y%m%d-%H%M%S')}"
    cfg = dict(tag=tag, scenarios=scenarios, policies=policies, n_reqs=n_reqs, warmup=warmup,
               concurrency=concurrency, replicas=replicas, model=model, n_prompts=n_prompts,
               rates=rates, min_tokens=min_tokens, max_tokens=max_tokens)
    seed_list = [int(s) for s in seeds.split(",")]
    print(f"tag={tag} gpu={GPU} seeds={seed_list} cfg={cfg}", flush=True)
    t = time.time()
    for seed, res in zip(seed_list, run_seed.map(seed_list, kwargs={"cfg": cfg}, return_exceptions=True)):
        if isinstance(res, BaseException):
            print(f"seed {seed} FAILED: {res!r}", flush=True)
            continue
        for s in res:
            print(f"seed {seed} {s['scenario']} {s['policy']:17s} p95={s['ttft_p95_ms']:.0f} "
                  f"rps={s['rps_steady'] or 0:.2f} hit={s['kv_hit_pct_counters'] or 0:.1f} "
                  f"err={s['errors']} split={s['replica_requests']} wall={s['wall_s']:.0f}s", flush=True)
    print(f"TAG {tag} finished in {time.time() - t:.0f}s", flush=True)
