#!/bin/bash
# Qwen4-35B-A3B (Unsloth MLX 4-bit) — Splash (>= 1.9.0) + Inco DFlash2 on Apple Silicon (M3+ / macOS 26.4+).
# On 96–128 GB Macs: pins full 10.7 GiB PLE table & routed experts in RAM with --max-memory 88G (~40 GiB OS headroom).
# On 24–64 GB Macs: keeps Splash automatic PLE/expert streaming & memory planning.
# Usage: ./start-splash.sh [start|stop|restart|status]
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPLASH="${SPLASH_BIN:-$(command -v splash || echo /opt/homebrew/bin/splash)}"
PORT="${QWEN4_PORT:-8012}"
REASONING="${QWEN4_REASONING:-high}"
STRICT_THINKING="${QWEN4_STRICT_THINKING:-on}"   # on | auto | off (1/true -> on, 0/false -> off)
IDLE_RELEASE="${QWEN4_IDLE_RELEASE:-20m}"
KV_FORMAT="${QWEN4_KV_FORMAT:-int8}"
STATE_FORMAT="${QWEN4_STATE_FORMAT:-fp32}"
MAX_CONCURRENT="${QWEN4_MAX_CONCURRENT:-}"       # optional, up to 64 in Splash 1.9.0 (default: 4)
DECODE_GAP="${QWEN4_DECODE_GAP:-}"               # optional prompt step target in ms (default: 500)
GPU_SHARE="${QWEN4_GPU_SHARE:-}"                 # optional Energy Mode 50..100 (default: 100)
LORA_DIR="${QWEN4_LORA:-}"                       # optional runtime PEFT LoRA adapter directory

# Auto-size PLE/expert residency and Metal memory cap by unified memory.
MEM_GB=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))
if (( MEM_GB >= 96 )); then
  DEFAULT_PLE_MEMORY="off"
  DEFAULT_EXPERT_MEMORY="off"
  DEFAULT_MAX_MEMORY="88G"
else
  DEFAULT_PLE_MEMORY="auto"
  DEFAULT_EXPERT_MEMORY="auto"
  DEFAULT_MAX_MEMORY=""
fi
PLE_MEMORY="${QWEN4_PLE_MEMORY:-$DEFAULT_PLE_MEMORY}"
EXPERT_MEMORY="${QWEN4_EXPERT_MEMORY:-$DEFAULT_EXPERT_MEMORY}"
MAX_MEMORY="${QWEN4_MAX_MEMORY:-$DEFAULT_MAX_MEMORY}"

MODEL_DIR="${QWEN4_MODEL_DIR:-$HOME/.omlx/models/Qwen4-35B-A3B-MLX-4bit}"
if [[ -z "${QWEN4_DRAFT_DIR:-}" ]]; then
  if [[ -f "$HOME/models/Qwen4-35B-A3B-DFlash2-incoai/model.safetensors" ]]; then
    DRAFT_DIR="$HOME/models/Qwen4-35B-A3B-DFlash2-incoai"
  else
    DRAFT_DIR="$HOME/models/Qwen4-35B-A3B-Dflash2"
  fi
else
  DRAFT_DIR="$QWEN4_DRAFT_DIR"
fi
PIDFILE="${QWEN4_PIDFILE:-$SCRIPT_DIR/splash.pid}"
LOG="${QWEN4_LOG:-$SCRIPT_DIR/logs/splash-serve.log}"
mkdir -p "$(dirname "$LOG")"

check_platform() {
  if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
    echo "ERROR: Splash requires an Apple Silicon Mac (arm64, Apple M3 or newer) running macOS 26.4+." >&2
    return 1
  fi
  local brand
  brand="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
  if [[ "$brand" =~ Apple\ M[12]([^0-9]|$) ]]; then
    echo "ERROR: Detected '$brand'. Splash requires Apple M3 or newer (Metal GPU family 9+) and macOS 26.4+." >&2
    echo "       Apple M1/M2 Macs are not supported by Splash — switch to the m1-m2 branch (nanoattention + DFlash2 / oMLX)." >&2
    return 1
  fi
  local ver major minor
  ver="$(sw_vers -productVersion 2>/dev/null || echo 0.0)"
  major="${ver%%.*}"
  minor="${ver#*.}"; minor="${minor%%.*}"; [[ "$minor" == "$ver" ]] && minor=0
  if (( major < 26 || (major == 26 && minor < 4) )); then
    echo "ERROR: Detected macOS $ver. Splash requires macOS 26.4 or later." >&2
    return 1
  fi
  if pmset -g 2>/dev/null | grep -qE 'powermode[[:space:]]+1'; then
    echo "WARNING: Low Power Mode is ON — GPU clocks are reduced. Switch to High Power Mode on AC." >&2
  fi
}

ready() { curl -sf -m 2 "http://127.0.0.1:${PORT}/ready" >/dev/null 2>&1; }

start() {
  check_platform || return 1
  if ready; then echo "Splash already serving on :${PORT}."; return 0; fi
  if lsof -i ":${PORT}" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Port ${PORT} is in use by another process." >&2
    lsof -i ":${PORT}" -sTCP:LISTEN >&2
    return 1
  fi
  local extra_args=()
  case "${STRICT_THINKING}" in
    0|false|FALSE|off|OFF|no|NO) extra_args+=(--strict-thinking off) ;;
    auto|AUTO)                   extra_args+=(--strict-thinking auto) ;;
    *)                           extra_args+=(--strict-thinking on) ;;
  esac
  if [[ -n "$MAX_MEMORY" && "$MAX_MEMORY" != "auto" ]]; then
    extra_args+=(--max-memory "$MAX_MEMORY")
  fi
  [[ -n "$MAX_CONCURRENT" ]] && extra_args+=(--max-concurrent-requests "$MAX_CONCURRENT")
  [[ -n "$DECODE_GAP" ]]     && extra_args+=(--decode-gap "$DECODE_GAP")
  [[ -n "$GPU_SHARE" ]]      && extra_args+=(--gpu-share "$GPU_SHARE")
  [[ -n "$LORA_DIR" ]]       && extra_args+=(--lora "$LORA_DIR")
  if [[ -n "${QWEN4_EXTRA_ARGS:-}" ]]; then
    read -r -a user_extra <<< "$QWEN4_EXTRA_ARGS"
    extra_args+=("${user_extra[@]}")
  fi
  nohup "$SPLASH" serve \
    --model unsloth/Qwen4-35B-A3B-MLX-4bit \
    --model-dir "$MODEL_DIR" \
    --draft-model "$DRAFT_DIR" \
    --served-model-name Qwen4-35B-A3B-MLX-DFlash2 \
    --port "$PORT" \
    --ple-memory "$PLE_MEMORY" \
    --expert-memory "$EXPERT_MEMORY" \
    --kv-format "$KV_FORMAT" \
    --state-format "$STATE_FORMAT" \
    --persistent-cache \
    --default-reasoning-effort "$REASONING" \
    --idle-release "$IDLE_RELEASE" \
    "${extra_args[@]}" \
    >> "$LOG" 2>&1 < /dev/null &
  echo $! > "$PIDFILE"
  for _ in $(seq 1 120); do
    ready && break
    kill -0 "$(cat "$PIDFILE")" 2>/dev/null || break
    sleep 1
  done
  if ready; then
    echo "Splash ($("$SPLASH" --version 2>/dev/null || echo 1.9.0)) serving on :${PORT} — model: Qwen4-35B-A3B-MLX-DFlash2 (draft=$(basename "$DRAFT_DIR"), ple=${PLE_MEMORY}, experts=${EXPERT_MEMORY}, kv=${KV_FORMAT}, state=${STATE_FORMAT}, max-mem=${MAX_MEMORY:-auto}, reasoning=${REASONING}, strict-thinking=${STRICT_THINKING}, idle-release=${IDLE_RELEASE})."
  else
    echo "Splash did not become ready — see $LOG" >&2
    tail -n 40 "$LOG" >&2
    return 1
  fi
}

stop() {
  if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    kill "$(cat "$PIDFILE")" && rm -f "$PIDFILE"
    for _ in $(seq 1 15); do
      lsof -i ":${PORT}" -sTCP:LISTEN >/dev/null 2>&1 || break
      sleep 1
    done
    echo "Splash stopped."
  else
    P=$(lsof -nP -tiTCP:"$PORT" -sTCP:LISTEN || true)
    [ -n "$P" ] && kill "$P" && echo "Splash stopped." || echo "No Splash PID running."
  fi
}

case "${1:-start}" in
  start)   start ;;
  stop)    stop ;;
  restart) stop; sleep 1; start ;;
  status)
    if ready; then
      echo "Splash ready on :${PORT}."
      curl -s -m 3 "http://127.0.0.1:${PORT}/status" | python3 -m json.tool 2>/dev/null | head -n 45
    else
      echo "Splash not serving on :${PORT}."
    fi
    ;;
  *) echo "usage: $0 [start|stop|restart|status]" >&2; exit 2 ;;
esac
