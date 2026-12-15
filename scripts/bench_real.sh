#!/usr/bin/env bash
# bench_real.sh - benchmark kvrouter against LIVE local inference replicas
# (llama.cpp `llama-server` or `ollama`) and print real TTFT / throughput numbers.
#
# For each routing strategy a fresh kvrouter is started in front of the replicas and
# driven by scripts/bench_client.py (shared-system-prompt streaming workload).
# The special strategy "direct" bypasses kvrouter and hits the first replica only.
#
# Examples
#   # 4 llama-server replicas started by scripts/demo_llama.sh (ports 8081-8084):
#   scripts/bench_real.sh --backend llama-server
#
#   # explicit replicas, compare all four policies:
#   scripts/bench_real.sh --backend llama-server \
#       --replicas http://127.0.0.1:8081,http://127.0.0.1:8082 \
#       --strategies round-robin,least-connections,prefix-only,prefix+load
#
#   # ollama (model must already be pulled: `ollama pull llama3.2:1b`):
#   scripts/bench_real.sh --backend ollama --model llama3.2:1b
#   # multiple ollama replicas = multiple servers on different ports, e.g.
#   #   OLLAMA_HOST=127.0.0.1:11435 ollama serve &   OLLAMA_HOST=127.0.0.1:11436 ollama serve &
#   scripts/bench_real.sh --backend ollama --model llama3.2:1b \
#       --replicas http://127.0.0.1:11435,http://127.0.0.1:11436
#
# Notes
#   * ollama has no /metrics, so each ollama replica is fronted by scripts/ollama_shim.py
#     (reports in-flight load as a vLLM-style gauge; no KV-cache telemetry). Without it
#     kvrouter's scraper would mark the replica unhealthy.
#   * llama-server must be started with --metrics (demo_llama.sh does) or kvrouter will
#     see it as unhealthy too.
#   * Each strategy uses a different prefix salt so one run cannot warm another run's
#     prompt cache; request streams are otherwise identical (same --seed).
#   * "cache hit" is llama-server's timings.cache_n / usage.prompt_tokens; ollama does not
#     report prompt-cache reuse, so it shows n/a there (compare TTFT instead).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

BACKEND=""
REPLICAS=""
MODEL=""
STRATEGIES="round-robin,prefix+load"
REQUESTS=48
CONCURRENCY=4
PREFIXES=4
PREFIX_BYTES=3000
MAX_TOKENS=48
SEED=42
ROUTER_PORT=18080
SHIM_BASE_PORT=19000
KVROUTER_BIN="${KVROUTER_BIN:-$ROOT/bin/kvrouter}"
OUT_DIR="${OUT_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/kvrouter-bench-real.XXXXXX")}"

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend) BACKEND="$2"; shift 2 ;;
    --replicas) REPLICAS="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --strategies) STRATEGIES="$2"; shift 2 ;;
    --requests) REQUESTS="$2"; shift 2 ;;
    --concurrency) CONCURRENCY="$2"; shift 2 ;;
    --prefixes) PREFIXES="$2"; shift 2 ;;
    --prefix-bytes) PREFIX_BYTES="$2"; shift 2 ;;
    --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --router-port) ROUTER_PORT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$BACKEND" in
  llama-server)
    : "${REPLICAS:=http://127.0.0.1:8081,http://127.0.0.1:8082,http://127.0.0.1:8083,http://127.0.0.1:8084}"
    : "${MODEL:=local}" ;;  # llama-server ignores the model field
  ollama)
    : "${REPLICAS:=http://127.0.0.1:11434}"
    if [[ -z "$MODEL" ]]; then echo "--model is required for --backend ollama (e.g. llama3.2:1b)" >&2; exit 2; fi ;;
  *) echo "--backend must be 'llama-server' or 'ollama'" >&2; usage >&2; exit 2 ;;
esac

for tool in curl python3 go; do
  command -v "$tool" >/dev/null || { echo "missing required tool: $tool" >&2; exit 1; }
done

IFS=',' read -r -a REPLICA_ARR <<<"$REPLICAS"
IFS=',' read -r -a STRATEGY_ARR <<<"$STRATEGIES"

PIDS=()
cleanup() {
  local pid
  for pid in ${PIDS[@]+"${PIDS[@]}"}; do kill "$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# ---- preflight: are the live replicas actually there? -------------------------------
echo "== preflight ($BACKEND, ${#REPLICA_ARR[@]} replica(s)) =="
for url in "${REPLICA_ARR[@]}"; do
  if [[ "$BACKEND" == "llama-server" ]]; then
    curl -fsS --max-time 3 "$url/health" >/dev/null \
      || { echo "llama-server at $url is not reachable (start it: scripts/demo_llama.sh up)" >&2; exit 1; }
    code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 "$url/metrics" || true)"
    [[ "$code" == "200" ]] \
      || { echo "llama-server at $url serves no /metrics (HTTP $code); restart it with --metrics" >&2; exit 1; }
  else
    tags="$(curl -fsS --max-time 3 "$url/api/tags")" \
      || { echo "ollama at $url is not reachable (start it: ollama serve)" >&2; exit 1; }
    if ! grep -q "\"$MODEL\"" <<<"$tags" && ! grep -q "\"${MODEL}:latest\"" <<<"$tags"; then
      echo "ollama at $url has no model '$MODEL'. Pull it: ollama pull $MODEL" >&2
      exit 1
    fi
  fi
  echo "ok  $url"
done
if [[ ${#REPLICA_ARR[@]} -lt 2 && "$STRATEGIES" != "direct" ]]; then
  echo "warning: only 1 replica; routing strategies cannot differ (use >=2 replicas for a meaningful comparison)" >&2
fi

# ---- build kvrouter ------------------------------------------------------------------
if [[ ! -x "$KVROUTER_BIN" || -n "$(find "$ROOT/cmd" "$ROOT/internal" -name '*.go' -newer "$KVROUTER_BIN" 2>/dev/null | head -1)" ]]; then
  echo "== building kvrouter -> $KVROUTER_BIN =="
  (cd "$ROOT" && mkdir -p "$(dirname "$KVROUTER_BIN")" && go build -o "$KVROUTER_BIN" ./cmd/kvrouter)
fi

# ---- backend URLs as kvrouter sees them ------------------------------------------------
BACKEND_URLS=()
if [[ "$BACKEND" == "ollama" ]]; then
  i=0
  for url in "${REPLICA_ARR[@]}"; do
    port=$((SHIM_BASE_PORT + i))
    python3 "$ROOT/scripts/ollama_shim.py" --listen "127.0.0.1:$port" --upstream "$url" &
    PIDS+=("$!")
    BACKEND_URLS+=("http://127.0.0.1:$port")
    i=$((i + 1))
  done
  sleep 0.5
else
  BACKEND_URLS=("${REPLICA_ARR[@]}")
fi
BACKENDS_CSV="$(IFS=','; echo "${BACKEND_URLS[*]}")"

RESULTS="$OUT_DIR/results.jsonl"
: >"$RESULTS"
echo "== workload: $REQUESTS reqs, concurrency $CONCURRENCY, $PREFIXES shared prefixes x ~$PREFIX_BYTES B, max_tokens $MAX_TOKENS (results: $RESULTS) =="

run_client() { # <url> <label> <salt>
  python3 "$ROOT/scripts/bench_client.py" run --url "$1" --label "$2" --salt "$3" --out "$RESULTS" \
    --model "$MODEL" --requests "$REQUESTS" --concurrency "$CONCURRENCY" --prefixes "$PREFIXES" \
    --prefix-bytes "$PREFIX_BYTES" --max-tokens "$MAX_TOKENS" --seed "$SEED" || true
}

n=0
for strat in "${STRATEGY_ARR[@]}"; do
  n=$((n + 1))
  if [[ "$strat" == "direct" ]]; then
    run_client "${BACKEND_URLS[0]}" "direct(replica-0)" "$n"
    continue
  fi
  "$KVROUTER_BIN" -listen "127.0.0.1:$ROUTER_PORT" -backends "$BACKENDS_CSV" -strategy "$strat" \
    -scrape-interval 250ms >"$OUT_DIR/kvrouter-$n.log" 2>&1 &
  rpid=$!
  PIDS+=("$rpid")

  # Wait until every replica has been scraped healthy.
  ready=0
  for _ in $(seq 1 40); do
    if curl -fsS --max-time 1 "http://127.0.0.1:$ROUTER_PORT/healthz" 2>/dev/null \
        | grep -q "\"healthy\":${#BACKEND_URLS[@]}"; then ready=1; break; fi
    sleep 0.25
  done
  if [[ $ready -ne 1 ]]; then
    echo "kvrouter never saw all ${#BACKEND_URLS[@]} replicas healthy; see $OUT_DIR/kvrouter-$n.log" >&2
    kill "$rpid" 2>/dev/null || true
    exit 1
  fi

  run_client "http://127.0.0.1:$ROUTER_PORT" "$strat" "$n"
  kill "$rpid" 2>/dev/null || true
  wait "$rpid" 2>/dev/null || true
done

echo
echo "== results: backend=$BACKEND replicas=${#REPLICA_ARR[@]} model=$MODEL =="
python3 "$ROOT/scripts/bench_client.py" report "$RESULTS"
