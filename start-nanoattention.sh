#!/bin/bash
# Start / stop Qwen4-35B-A3B (uniform Q4_g64) + RadixArk DFlash2 via nanoattention (>= v0.3.90) on Apple M1 / M2 Macs (64 GB+ RAM).
# Pure FP32 KV/GDN, async .nkv/.df2 cartridge cache, Firelang NEON CPU kernels (set NANO_USE_FIRE=0 for Zig fallback),
# and optional 4-kernel M1 Max prefill patch toggles.
# Usage: ./start-nanoattention.sh [start|stop|restart|status|test]
set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${QWEN4_NANO_REPO:-$HOME/src/nanoattention}"
PYTHON="${QWEN4_PYTHON:-$REPO_DIR/.venv/bin/python3}"
BINARY="${QWEN4_NANO_BIN:-$REPO_DIR/zig-out/bin/nano}"
KNOBS="${QWEN4_KNOBS:-$REPO_DIR/tools/m1_max_dflash_knobs.json}"
MODEL_DIR="${QWEN4_MODEL_DIR:-$HOME/models/qwen4-35b-a3b-4bit}"
DRAFT_DIR="${QWEN4_DRAFT_DIR:-$HOME/models/qwen4-35b-a3b-dflash2}"
CACHE_DIR="${QWEN4_CACHE_DIR:-$HOME/.cache/nanoattention-kv}"
CACHE_MAX_GB="${QWEN4_CACHE_MAX_GB:-12}"
HOST="${QWEN4_NANO_HOST:-127.0.0.1}"
PORT="${QWEN4_NANO_PORT:-8088}"
CONTEXT="${QWEN4_CONTEXT:-262144}"
MAX_TOKENS="${QWEN4_MAX_TOKENS:-32768}"
REASONING="${QWEN4_REASONING:-low}"
API_KEY="${NANOATTENTION_API_KEY:-local}"
LOG="${QWEN4_NANO_LOG:-$SCRIPT_DIR/logs/nanoattention.log}"
PIDFILE="${QWEN4_NANO_PID:-$SCRIPT_DIR/logs/nanoattention.pid}"

mkdir -p "$(dirname "$LOG")" "$(dirname "$PIDFILE")" "$CACHE_DIR"

preflight() {
  if [ "$(uname -m)" != "arm64" ]; then
    echo "ERROR: Apple Silicon (arm64) required." >&2
    return 1
  fi
  local os_ver os_major mem_bytes mem_gb
  os_ver="$(sw_vers -productVersion 2>/dev/null || echo 0)"
  os_major="${os_ver%%.*}"
  if [ "${os_major:-0}" -lt 15 ]; then
    echo "ERROR: macOS 15.0+ required (detected ${os_ver})." >&2
    return 1
  fi
  mem_bytes="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
  mem_gb="$(( mem_bytes / 1073741824 ))"
  if [ "$mem_gb" -gt 0 ] && [ "$mem_gb" -lt 60 ]; then
    echo "WARNING: Detected ${mem_gb} GB unified memory. nanoattention keeps the ~30 GiB Q4_g64 checkpoint resident in RAM." >&2
    echo "         On 24-48 GB M1/M2 Macs, use ./start-omlx.sh (oMLX + SSD N-gram PLE offload) instead." >&2
  fi
  for p in "$PYTHON" "$BINARY" "$KNOBS" "$MODEL_DIR" "$DRAFT_DIR"; do
    if [ ! -e "$p" ]; then
      echo "ERROR: Required path missing: $p" >&2
      echo "       Override via QWEN4_NANO_REPO / QWEN4_MODEL_DIR / QWEN4_DRAFT_DIR or see README.md." >&2
      return 1
    fi
  done
}

ready() { curl -sf -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; }

start() {
  if ready; then
    echo "nanoattention already serving on http://${HOST}:${PORT}/v1"
    return 0
  fi
  preflight || return 1
  if lsof -nP -iTCP:"${PORT}" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "ERROR: Port ${PORT} is already in use. Set QWEN4_NANO_PORT=<free-port>." >&2
    return 1
  fi
  rm -f "$PIDFILE"

  # Verified M1 Max knobs + optional 4-kernel prefill patch switches (harmless no-ops on stock builds)
  NANOATTENTION_API_KEY="$API_KEY" \
  NANO_ALIGN_MOE=0 \
  NANO_DFLASH_VERIFY_MAX=8 \
  NANO_PREFILL_GDN_OPT="${NANO_PREFILL_GDN_OPT:-1}" \
  NANO_PREFILL_QSA_REGFILL="${NANO_PREFILL_QSA_REGFILL:-1}" \
  NANO_PREFILL_SWZ="${NANO_PREFILL_SWZ:-1}" \
  NANO_PREFILL_SMALL_2S="${NANO_PREFILL_SMALL_2S:-1}" \
  nohup "$PYTHON" -u "$REPO_DIR/tools/qwen4_adapter.py" \
    "$MODEL_DIR" \
    --binary "$BINARY" \
    --knobs "$KNOBS" \
    --draft "$DRAFT_DIR" \
    --cache-dir "$CACHE_DIR" \
    --cache-max-gb "$CACHE_MAX_GB" \
    --host "$HOST" \
    --port "$PORT" \
    --context "$CONTEXT" \
    --max-tokens "$MAX_TOKENS" \
    --reasoning-effort "$REASONING" \
    >> "$LOG" 2>&1 < /dev/null &
  echo $! > "$PIDFILE"

  for _ in $(seq 1 90); do
    ready && break
    kill -0 "$(cat "$PIDFILE")" 2>/dev/null || break
    sleep 1
  done

  if ready; then
    echo "nanoattention ready on http://${HOST}:${PORT}/v1 (model: qwen4-35b-a3b, context=${CONTEXT}, reasoning=${REASONING}, cache=${CACHE_MAX_GB}GB)."
    curl -sf -m 3 -H "Authorization: Bearer ${API_KEY}" "http://127.0.0.1:${PORT}/v1/models" | python3 -m json.tool 2>/dev/null | head -n 30 || true
  else
    echo "ERROR: nanoattention did not become ready — see $LOG" >&2
    tail -n 40 "$LOG" >&2
    return 1
  fi
}

stop() {
  if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    kill "$(cat "$PIDFILE")"
    for _ in $(seq 1 15); do
      lsof -nP -iTCP:"${PORT}" -sTCP:LISTEN >/dev/null 2>&1 || break
      sleep 1
    done
    rm -f "$PIDFILE"
    echo "nanoattention stopped."
  else
    P="$(lsof -nP -tiTCP:"$PORT" -sTCP:LISTEN || true)"
    [ -n "$P" ] && kill "$P" && echo "nanoattention stopped." || echo "No nanoattention PID running on :${PORT}."
  fi
}

test_live() {
  curl -sf "http://127.0.0.1:${PORT}/v1/chat/completions" \
    -H "Authorization: Bearer ${API_KEY}" \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Reply with one word: READY"}],"max_tokens":24,"temperature":0.0,"reasoning_effort":"off"}'
  echo ""
}

case "${1:-start}" in
  start)   start ;;
  stop)    stop ;;
  restart) stop; sleep 1; start ;;
  status)
    if ready; then
      curl -sf -m 3 "http://127.0.0.1:${PORT}/health"; echo ""
      curl -sf -m 3 -H "Authorization: Bearer ${API_KEY}" "http://127.0.0.1:${PORT}/v1/models" | python3 -m json.tool 2>/dev/null
    else
      echo "nanoattention not serving on :${PORT}."
      exit 1
    fi
    ;;
  test) test_live ;;
  *) echo "usage: $0 [start|stop|restart|status|test]" >&2; exit 2 ;;
esac
