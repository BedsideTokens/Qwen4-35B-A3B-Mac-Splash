#!/bin/bash
# Qwen4-35B-A3B (oQ3h/oQ4h/oQ4e/oQ6e + DFlash2 or Lightning MTP) via oMLX (>= 0.8.7) on Apple Silicon M1/M2 (>= 24 GB, macOS 15+).
# Usage: ./start-omlx.sh [start|stop|restart|status]
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OMLX="${OMLX_BIN:-$(command -v omlx || echo "$HOME/.omlx/bin/omlx")}"
PORT="${QWEN4_OMLX_PORT:-8014}"
HOST="${QWEN4_OMLX_HOST:-127.0.0.1}"
MODEL_ROOT="${QWEN4_OMLX_MODEL_ROOT:-$HOME/.omlx/models}"
MEM_GUARD="${QWEN4_MEMORY_GUARD:-balanced}"
MAX_CONC="${QWEN4_MAX_CONCURRENT:-4}"
PIDFILE="${QWEN4_OMLX_PIDFILE:-$SCRIPT_DIR/omlx.pid}"
LOG="${QWEN4_OMLX_LOG:-$SCRIPT_DIR/logs/omlx-serve.log}"
mkdir -p "$(dirname "$LOG")"

check_platform() {
  if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
    echo "ERROR: oMLX requires an Apple Silicon Mac (arm64, M1 or newer) running macOS 15.0+." >&2
    return 1
  fi
  local ver major
  ver="$(sw_vers -productVersion 2>/dev/null || echo 0.0)"
  major="${ver%%.*}"
  if (( major < 15 )); then
    echo "ERROR: Detected macOS $ver. oMLX requires macOS 15.0 (Sequoia) or later." >&2
    return 1
  fi
  local mem_bytes mem_gb
  mem_bytes="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
  mem_gb=$(( mem_bytes / 1073741824 ))
  if (( mem_gb > 0 && mem_gb < 24 )); then
    echo "ERROR: Detected ${mem_gb} GB unified memory. Qwen4-35B-A3B on oMLX requires at least 24 GB (oQ3h-mtp / oQ3e-mtp + SSD PLE offload = ~16.9 GiB weights)." >&2
    return 1
  fi
  if [ ! -x "$OMLX" ]; then
    echo "ERROR: omlx binary not found at $OMLX. Install oMLX >= 0.8.7 first (DMG or Homebrew)." >&2
    return 1
  fi
}

ready() {
  local check_host="$HOST"
  [ "$check_host" = "0.0.0.0" ] && check_host="127.0.0.1"
  curl -sf -m 2 "http://${check_host}:${PORT}/v1/models" >/dev/null 2>&1
}

start() {
  check_platform || return 1
  if ready; then echo "oMLX already serving on ${HOST}:${PORT}."; return 0; fi
  if lsof -nP -iTCP:"${PORT}" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "ERROR: Port ${PORT} is already in use by another process." >&2
    lsof -nP -iTCP:"${PORT}" -sTCP:LISTEN >&2
    return 1
  fi
  if [ ! -d "$MODEL_ROOT" ]; then
    echo "ERROR: Model directory $MODEL_ROOT does not exist. Download an oQ*-mtp checkpoint first." >&2
    return 1
  fi

  nohup "$OMLX" serve \
    --model-dir "$MODEL_ROOT" \
    --host "$HOST" \
    --port "$PORT" \
    --memory-guard "$MEM_GUARD" \
    --max-concurrent-requests "$MAX_CONC" \
    --paged-ssd-cache-max-size auto \
    --headless \
    >> "$LOG" 2>&1 < /dev/null &
  echo $! > "$PIDFILE"

  for _ in $(seq 1 90); do
    ready && break
    kill -0 "$(cat "$PIDFILE")" 2>/dev/null || break
    sleep 1
  done

  if ready; then
    echo "oMLX serving on http://${HOST}:${PORT}/v1 (model-dir=${MODEL_ROOT}, memory-guard=${MEM_GUARD})."
    curl -sf -m 3 "http://127.0.0.1:${PORT}/v1/models" | python3 -m json.tool 2>/dev/null | head -n 30 || true
  else
    echo "ERROR: oMLX did not become ready — see $LOG" >&2
    tail -n 40 "$LOG" >&2
    return 1
  fi
}

stop() {
  if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    kill "$(cat "$PIDFILE")" && rm -f "$PIDFILE"
    for _ in $(seq 1 15); do
      lsof -nP -iTCP:"${PORT}" -sTCP:LISTEN >/dev/null 2>&1 || break
      sleep 1
    done
    echo "oMLX stopped."
  else
    P="$(lsof -nP -tiTCP:"$PORT" -sTCP:LISTEN || true)"
    [ -n "$P" ] && kill "$P" && echo "oMLX stopped." || echo "No oMLX PID running on :${PORT}."
  fi
}

case "${1:-start}" in
  start)   start ;;
  stop)    stop ;;
  restart) stop; sleep 1; start ;;
  status)
    if ready; then
      echo "oMLX ready on http://${HOST}:${PORT}/v1"
      curl -sf -m 3 "http://127.0.0.1:${PORT}/v1/models" | python3 -m json.tool 2>/dev/null | head -n 35
    else
      echo "oMLX not serving on :${PORT}."
    fi
    ;;
  *) echo "usage: $0 [start|stop|restart|status]" >&2; exit 2 ;;
esac
