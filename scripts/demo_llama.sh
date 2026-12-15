#!/usr/bin/env bash
# demo_llama.sh - local multi-replica llama.cpp `llama-server` + kvrouter demo.
#
# Starts N llama-server replicas (Metal on Apple Silicon, with --metrics so kvrouter can
# scrape llamacpp:* telemetry, and --cache-reuse for KV prefix reuse) and a kvrouter in
# front of them. Zero cost, real KV cache.
#
# Prerequisites
#   brew install llama.cpp                     # provides `llama-server`
#   mkdir -p models && huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct-GGUF \
#       qwen2.5-1.5b-instruct-q4_k_m.gguf --local-dir models      # ~1 GB
#   export MODEL_PATH=./models/qwen2.5-1.5b-instruct-q4_k_m.gguf
#
# Usage
#   scripts/demo_llama.sh up        # start replicas + kvrouter in the background
#   scripts/demo_llama.sh status    # health of each process + kvrouter /healthz
#   scripts/demo_llama.sh curl      # send two requests with a shared prefix, show routing headers
#   scripts/demo_llama.sh bench     # scripts/bench_real.sh against these replicas
#   scripts/demo_llama.sh logs      # tail kvrouter log
#   scripts/demo_llama.sh down      # stop everything
#   scripts/demo_llama.sh check     # print the commands that `up` would run (no processes started)
#
# Environment (defaults in brackets)
#   MODEL_PATH     path to a .gguf model            [./models/qwen2.5-1.5b-instruct-q4_k_m.gguf]
#   REPLICAS       number of llama-server replicas  [4]
#   BASE_PORT      first replica port (+1 each)     [8081]
#   ROUTER_PORT    kvrouter listen port             [8080]
#   CTX_SIZE       total ctx; split across slots    [8192]
#   PARALLEL       slots per replica                [4]
#   CACHE_REUSE    --cache-reuse min chunk (tokens) [256]
#   STRATEGY       kvrouter strategy                [prefix+load]
#   LLAMA_SERVER   llama-server binary              [llama-server]
#   STATE_DIR      pid/log directory                [./.demo-llama]
#
# Endpoints once up: kvrouter http://127.0.0.1:$ROUTER_PORT/v1/chat/completions,
# kvrouter metrics /metrics, replicas http://127.0.0.1:$((BASE_PORT+i)).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_PATH="${MODEL_PATH:-$ROOT/models/qwen2.5-1.5b-instruct-q4_k_m.gguf}"
REPLICAS="${REPLICAS:-4}"
BASE_PORT="${BASE_PORT:-8081}"
ROUTER_PORT="${ROUTER_PORT:-8080}"
CTX_SIZE="${CTX_SIZE:-8192}"
PARALLEL="${PARALLEL:-4}"
CACHE_REUSE="${CACHE_REUSE:-256}"
STRATEGY="${STRATEGY:-prefix+load}"
LLAMA_SERVER="${LLAMA_SERVER:-llama-server}"
STATE_DIR="${STATE_DIR:-$ROOT/.demo-llama}"
KVROUTER_BIN="${KVROUTER_BIN:-$ROOT/bin/kvrouter}"

replica_urls() {
  local i out=""
  for ((i = 0; i < REPLICAS; i++)); do out+="${out:+,}http://127.0.0.1:$((BASE_PORT + i))"; done
  echo "$out"
}

replica_cmd() { # <index>
  echo "$LLAMA_SERVER -m $MODEL_PATH --host 127.0.0.1 --port $((BASE_PORT + $1))" \
       "--parallel $PARALLEL --ctx-size $CTX_SIZE --metrics --cache-reuse $CACHE_REUSE"
}

router_cmd() {
  echo "$KVROUTER_BIN -listen 127.0.0.1:$ROUTER_PORT -backends $(replica_urls) -strategy $STRATEGY"
}

need() { command -v "$1" >/dev/null 2>&1 || { echo "error: '$1' not found. $2" >&2; exit 1; }; }

cmd_check() {
  local i
  for ((i = 0; i < REPLICAS; i++)); do replica_cmd "$i"; done
  router_cmd
}

cmd_up() {
  need "$LLAMA_SERVER" "Install llama.cpp (brew install llama.cpp) or set LLAMA_SERVER=/path/to/llama-server."
  need go "Needed to build kvrouter."
  [[ -f "$MODEL_PATH" ]] || { echo "error: model not found at $MODEL_PATH (see header of this script for the download command)" >&2; exit 1; }
  mkdir -p "$STATE_DIR" "$(dirname "$KVROUTER_BIN")"
  [[ ! -f "$STATE_DIR/pids" ]] || { echo "error: already running (pids in $STATE_DIR/pids); run '$0 down' first" >&2; exit 1; }
  : >"$STATE_DIR/pids"

  echo "== building kvrouter =="
  (cd "$ROOT" && go build -o "$KVROUTER_BIN" ./cmd/kvrouter)

  local i
  for ((i = 0; i < REPLICAS; i++)); do
    # shellcheck disable=SC2046
    $(replica_cmd "$i") >"$STATE_DIR/replica-$i.log" 2>&1 &
    echo "$!" >>"$STATE_DIR/pids"
    echo "started replica-$i on :$((BASE_PORT + i)) (pid $!)"
  done

  echo "== waiting for replicas to load the model =="
  for ((i = 0; i < REPLICAS; i++)); do
    local ok=0 n
    for n in $(seq 1 120); do
      if curl -fsS --max-time 2 "http://127.0.0.1:$((BASE_PORT + i))/health" >/dev/null 2>&1; then ok=1; break; fi
      sleep 1
    done
    [[ $ok -eq 1 ]] || { echo "replica-$i never became healthy; see $STATE_DIR/replica-$i.log" >&2; cmd_down; exit 1; }
    echo "replica-$i healthy"
  done

  # shellcheck disable=SC2046
  $(router_cmd) >"$STATE_DIR/kvrouter.log" 2>&1 &
  echo "$!" >>"$STATE_DIR/pids"
  echo "started kvrouter on :$ROUTER_PORT (pid $!, strategy $STRATEGY)"
  sleep 1
  curl -fsS "http://127.0.0.1:$ROUTER_PORT/healthz" && echo
  echo "Try: $0 curl   |   $0 bench   |   $0 down"
}

cmd_down() {
  if [[ -f "$STATE_DIR/pids" ]]; then
    local pid
    while read -r pid; do kill "$pid" 2>/dev/null || true; done <"$STATE_DIR/pids"
    rm -f "$STATE_DIR/pids"
    echo "stopped"
  else
    echo "nothing to stop"
  fi
}

cmd_status() {
  local i
  for ((i = 0; i < REPLICAS; i++)); do
    if curl -fsS --max-time 2 "http://127.0.0.1:$((BASE_PORT + i))/health" >/dev/null 2>&1; then
      echo "replica-$i :$((BASE_PORT + i)) healthy  $(curl -fsS --max-time 2 "http://127.0.0.1:$((BASE_PORT + i))/metrics" 2>/dev/null | grep -E '^llamacpp:(requests_processing|requests_deferred|kv_cache_usage_ratio) ' | tr '\n' ' ')"
    else
      echo "replica-$i :$((BASE_PORT + i)) DOWN"
    fi
  done
  curl -fsS --max-time 2 "http://127.0.0.1:$ROUTER_PORT/healthz" 2>/dev/null || echo "kvrouter DOWN"
  echo
}

cmd_curl() {
  local sys="You are a meticulous assistant. $(printf 'Always answer in one short sentence and cite no sources. %.0s' $(seq 1 30))"
  local q
  for q in "What is a KV cache?" "What is prefix caching?"; do
    echo "--- $q"
    curl -sS -D - -o /dev/null "http://127.0.0.1:$ROUTER_PORT/v1/chat/completions" \
      -H 'Content-Type: application/json' \
      -d "{\"model\":\"local\",\"max_tokens\":24,\"messages\":[{\"role\":\"system\",\"content\":\"$sys\"},{\"role\":\"user\",\"content\":\"$q\"}]}" \
      | grep -i '^x-kvrouter'
  done
  echo "(both requests share a system prompt, so the second should report the same replica with strategy prefix_hit)"
}

case "${1:-}" in
  up) cmd_up ;;
  down) cmd_down ;;
  status) cmd_status ;;
  curl) cmd_curl ;;
  logs) tail -f "$STATE_DIR/kvrouter.log" ;;
  check) cmd_check ;;
  bench)
    shift
    exec "$ROOT/scripts/bench_real.sh" --backend llama-server --replicas "$(replica_urls)" --router-port "$((ROUTER_PORT + 10000))" "$@" ;;
  ""|-h|--help|help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//' ;;
  *) echo "unknown command: $1 (try: up down status curl bench logs check)" >&2; exit 2 ;;
esac
