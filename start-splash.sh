#!/bin/bash
# Qwen4-35B-A3B (Unsloth MLX 4-bit) — Splash 1.7.7 + RadixArk DFlash2 + Looped-Qwen4-35B-A3B on Apple Silicon.
# Usage:
#   ./start-splash.sh [start|stop|restart|status]
#   QWEN4_LOOP=t3 ./start-splash.sh restart     # default: 3-pass looped reasoning (mlx/default_t3)
#   QWEN4_LOOP=t2 ./start-splash.sh restart     # faster 2-pass looped reasoning (mlx/default_t2)
#   QWEN4_LOOP=off ./start-splash.sh restart    # base T=1 (fastest decode, no loop adapter)
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPLASH="${SPLASH_BIN:-$(command -v splash || echo /opt/homebrew/bin/splash)}"
PORT="${QWEN4_PORT:-8012}"
REASONING="${QWEN4_REASONING:-high}"
IDLE_RELEASE="${QWEN4_IDLE_RELEASE:-10m}"
SERVED_NAME="${QWEN4_SERVED_NAME:-Qwen4-35B-A3B-MLX-DFlash2}"
MODEL_DIR="${QWEN4_MODEL_DIR:-$HOME/.omlx/models/Qwen4-35B-A3B-MLX-4bit}"
DRAFT_DIR="${QWEN4_DRAFT_DIR:-$HOME/models/Qwen4-35B-A3B-Dflash2}"
LOOP_MODE="${QWEN4_LOOP:-t3}"
LOOP_ROOT="${QWEN4_LOOP_ROOT:-$HOME/models/Looped-Qwen4-35B-A3B}"
LOOP_ADAPTER="${QWEN4_LOOP_ADAPTER:-}"
PIDFILE="${QWEN4_PIDFILE:-$SCRIPT_DIR/splash.pid}"
LOG="${QWEN4_LOG:-$SCRIPT_DIR/logs/splash-serve.log}"
mkdir -p "$(dirname "$LOG")"

if [[ -z "$LOOP_ADAPTER" ]]; then
  case "$LOOP_MODE" in
    t3|3)             LOOP_ADAPTER="$LOOP_ROOT/mlx/default_t3" ;;
    t2|2)             LOOP_ADAPTER="$LOOP_ROOT/mlx/default_t2" ;;
    off|none|0|1|t1)  LOOP_ADAPTER="" ;;
    *)
      echo "Invalid QWEN4_LOOP='$LOOP_MODE' (expected t3, t2, or off; or set QWEN4_LOOP_ADAPTER=/path/to/mlx/default_t3)." >&2
      exit 2
      ;;
  esac
fi

ready() { curl -sf -m 2 "http://127.0.0.1:${PORT}/ready" >/dev/null 2>&1; }

start() {
  if ready; then echo "Splash already serving on :${PORT}."; return 0; fi
  if lsof -i ":${PORT}" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Port ${PORT} is in use by another process." >&2
    lsof -i ":${PORT}" -sTCP:LISTEN >&2
    return 1
  fi
  ARGS=(
    serve
    --model unsloth/Qwen4-35B-A3B-MLX-4bit
    --model-dir "$MODEL_DIR"
    --draft-model "$DRAFT_DIR"
    --served-model-name "$SERVED_NAME"
    --port "$PORT"
    --persistent-cache
    --default-reasoning-effort "$REASONING"
    --idle-release "$IDLE_RELEASE"
  )
  LOOP_LABEL="off (base T=1)"
  if [[ -n "$LOOP_ADAPTER" ]]; then
    if [[ ! -f "$LOOP_ADAPTER/loop_adapter_mlx.json" ]]; then
      echo "Loop adapter not found at: $LOOP_ADAPTER" >&2
      echo "Download it with:" >&2
      echo "  hf download sliderforthewin/Looped-Qwen4-35B-A3B --include \"mlx/default_t2/*\" \"mlx/default_t3/*\" --local-dir \"$LOOP_ROOT\"" >&2
      echo "Or run without looping: QWEN4_LOOP=off $0 start" >&2
      return 1
    fi
    ARGS+=(--loop-adapter "$LOOP_ADAPTER")
    LOOP_LABEL="$LOOP_MODE ($LOOP_ADAPTER)"
  fi
  nohup "$SPLASH" "${ARGS[@]}" >> "$LOG" 2>&1 < /dev/null &
  echo $! > "$PIDFILE"
  for _ in $(seq 1 120); do
    ready && break
    kill -0 "$(cat "$PIDFILE")" 2>/dev/null || break
    sleep 1
  done
  if ready; then
    echo "Splash serving on :${PORT} — model: ${SERVED_NAME} (loop=${LOOP_LABEL}, reasoning=${REASONING}, idle-release=${IDLE_RELEASE})."
  else
    echo "Splash did not become ready — see $LOG" >&2
    tail -n 40 "$LOG" >&2
    return 1
  fi
}

stop() {
  local P=""
  if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    P="$(cat "$PIDFILE")"
  else
    P="$(lsof -nP -tiTCP:"$PORT" -sTCP:LISTEN 2>/dev/null | head -n 1 || true)"
  fi
  if [[ -n "$P" ]]; then
    kill -INT "$P" 2>/dev/null || kill "$P" 2>/dev/null || true
    for _ in $(seq 1 20); do
      if ! kill -0 "$P" 2>/dev/null && ! lsof -i ":${PORT}" -sTCP:LISTEN >/dev/null 2>&1; then
        break
      fi
      sleep 1
    done
    rm -f "$PIDFILE"
    echo "Splash stopped."
  else
    rm -f "$PIDFILE"
    echo "No Splash PID running."
  fi
}

case "${1:-start}" in
  start)   start ;;
  stop)    stop ;;
  restart) stop; sleep 1; start ;;
  status)
    if ready; then
      echo "Splash ready on :${PORT}."
      curl -s -m 3 "http://127.0.0.1:${PORT}/status" | python3 -m json.tool 2>/dev/null | head -n 35
    else
      echo "Splash not serving on :${PORT}."
    fi
    ;;
  *) echo "usage: $0 [start|stop|restart|status]" >&2; exit 2 ;;
esac
