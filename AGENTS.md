# Agent Installation Guide (`AGENTS.md`)

If a user points you to this repository and asks you to install or run **Qwen4-35B-A3B** on their Apple Silicon Mac, follow this procedure step by step.

> **Agent Branch Selector (Run Before Anything Else):**
> Check `sysctl -n machdep.cpu.brand_string` and `sw_vers -productVersion` first and route automatically:
>
> | Detected Mac | Branch to Use | Stack & Checkpoint | Status |
> |---|---|---|---|
> | **Apple M3 / M4 / M5 / M6** + **macOS ≥ 26.4** | **`main`** *(this branch)* | Splash `>= 1.9.0` + `unsloth/Qwen4-35B-A3B-MLX-4bit` + `incoai/Qwen4-35B-A3B-DFlash2` + resident PLE (96–128 GB) + `--strict-thinking on` | **Verified on M4 Max 128 GB** |
> | **Apple M1 / M2** *(any variant, ≥ 24 GB)* **or macOS 15.0 – 26.3** | **`m1-m2`** (`git checkout m1-m2`) | **`nanoattention v0.3.86` (+ M1 Max prefill patch) + DFlash2** (64 GB+) or **`oMLX >= 0.8.5` + `oQ*-mtp` + Lightning MTP + SSD PLE offload** (24–48 GB / DMG) | **Verified on M1 Max 64 GB** |
>
> **Stop immediately on M1/M2 or macOS < 26.4** if staying on `main` — Splash does not support M1/M2. Switch to `m1-m2` (`git checkout m1-m2`) and follow `m1-m2`'s `AGENTS.md`.

## 1. Pre-flight Checks (Do Not Skip)

Run these read-only checks before installing or downloading anything:

```bash
uname -m                           # must be arm64 (Apple Silicon)
sysctl -n machdep.cpu.brand_string # MUST be Apple M3 or newer (M1 / M2 are NOT supported!)
sw_vers -productVersion            # must be >= 26.4 (required by Splash)
sysctl -n hw.memsize               # unified memory in bytes
df -h "$HOME"                      # need >= 45 GB free for MLX 4-bit + DFlash2 + cache
lsof -nP -iTCP:8012 -sTCP:LISTEN   # check if default port 8012 is free
```

### Choose the Checkpoint Based on Unified Memory

| Unified Memory | Recommended Command / Model | Notes |
|---|---|---|
| **96–128 GB** *(tested on 128 GB M4 Max)* | `unsloth/Qwen4-35B-A3B-MLX-4bit` (~33 GiB, text + vision) + `incoai/Qwen4-35B-A3B-DFlash2` (0.79 GiB) | `start-splash.sh` automatically sets `--ple-memory off --expert-memory off --kv-format int8 --state-format fp32 --max-memory 88G` (zero SSD PLE reads, ~40 GiB headroom for macOS/apps) |
| **32–64 GB** *(untested directly)* | Same MLX 4-bit + `incoai/Qwen4-35B-A3B-DFlash2` (or `mlx-community/Qwen4-35B-A3B-4bit`) | `start-splash.sh` keeps `--ple-memory auto --expert-memory auto` (streams the ~10.7 GiB PLE table from SSD); optionally add `--ple-file-cache on` or `--kv-format nvfp4` on 48–64 GB |
| **16–24 GB** *(untested directly)* | `splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` / `:UD-IQ2_M` / `Jundot/Qwen4-35B-A3B-oQ3h-mtp` | Smaller GGUF / `oQh v2` + `--kv-format nvfp4` + SSD PLE/expert streaming keeps 1M context viable |

If the CPU is not `arm64`, if `machdep.cpu.brand_string` reports **Apple M1 or M2** (any variant — base/Pro/Max/Ultra), or if `sw_vers` is below **macOS 26.4**, **stop immediately**, inform the user that Splash requires **Apple M3 or newer** on **macOS 26.4+**, and switch to the **`m1-m2` branch**.

## 2. Install or Upgrade Splash (`>= 1.9.0`)

```bash
if ! command -v splash >/dev/null 2>&1; then
  brew tap incoai/tap
  brew install splash
else
  HOMEBREW_NO_INSTALL_CLEANUP=1 brew update && HOMEBREW_NO_INSTALL_CLEANUP=1 brew upgrade splash
fi
splash --version   # verify >= 1.9.0
```

> Using `HOMEBREW_NO_INSTALL_CLEANUP=1` avoids removing an older Splash cellar while other local Splash servers are still running on other ports.

Do **not** kill other running Splash or oMLX instances on other ports (e.g., `:8000`, `:8002`, `:8010`). If `:8012` is already in use, pick another free port via `QWEN4_PORT=<port>`.

## 3. Download Weights & DFlash2 Drafter (32 GB+ MLX Path)

```bash
mkdir -p "$HOME/.omlx/models" "$HOME/models"
hf download unsloth/Qwen4-35B-A3B-MLX-4bit --local-dir "$HOME/.omlx/models/Qwen4-35B-A3B-MLX-4bit"
hf download incoai/Qwen4-35B-A3B-DFlash2 --local-dir "$HOME/models/Qwen4-35B-A3B-DFlash2-incoai"
```

*(Tip: If an older `huggingface_hub` stalls or crawls, use Splash's bundled Python under `$(brew --prefix splash)/libexec/python/bin/python3` with `huggingface_hub.snapshot_download` for full-speed Xet downloads.)*

## 4. Start & Verify the Server

```bash
./start-splash.sh start
curl -sf http://127.0.0.1:${QWEN4_PORT:-8012}/ready
curl -sf http://127.0.0.1:${QWEN4_PORT:-8012}/v1/models
```

Optional Splash `1.9.0` overrides in `start-splash.sh`:
- `QWEN4_STRICT_THINKING=on|auto|off` (default `on`)
- `QWEN4_MAX_CONCURRENT=16` (up to `64`; Splash default `4`)
- `QWEN4_DECODE_GAP=500` (prompt step time in ms for concurrent decode smoothness)
- `QWEN4_GPU_SHARE=75` (Energy Mode 50–100% for quieter fans)
- `QWEN4_LORA=/path/to/peft-adapter` (runtime PEFT LoRA adapter)

Run a quick live completion test to confirm DFlash2 drafting and reasoning work:

```bash
curl -sf http://127.0.0.1:${QWEN4_PORT:-8012}/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-MLX-DFlash2",
    "messages": [{"role": "user", "content": "Reply with one word: READY"}],
    "max_tokens": 64,
    "reasoning_effort": "low"
  }'
```

## 5. Wire into `pi` (Optional — Ask or Backup First)

Always back up `~/.pi/agent/models.json` before editing, then merge `pi/models-snippet.json` under `"providers"`:
- Keep `"baseUrl": "http://127.0.0.1:8012/v1"` (loopback only — do **not** bind `0.0.0.0` unless the user explicitly asks).
- Do not overwrite other existing providers in `models.json`.

## 6. Rules & Guardrails

- **Never expose the server on `0.0.0.0`** without explicit user approval and `--api-key`.
- **Never commit personal paths, private IPs, SSH hostnames, API keys, or credentials.**
- **Never add AI co-author trailers or attribution to git commits.**
