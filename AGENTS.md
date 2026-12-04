# Agent Installation Guide (`AGENTS.md`)

If a user points you to this repository and asks you to install or run **Qwen4-35B-A3B** on their Apple Silicon Mac, follow this procedure step by step.

## 1. Pre-flight Checks (Do Not Skip)

Run these read-only checks before installing or downloading anything:

```bash
uname -m                          # must be arm64 (Apple Silicon)
sw_vers -productVersion           # must be >= 26 (required by Splash 1.7.6)
sysctl -n hw.memsize              # unified memory in bytes
df -h "$HOME"                     # need >= 45 GB free for MLX 4-bit + DFlash2 + cache
lsof -nP -iTCP:8012 -sTCP:LISTEN  # check if default port 8012 is free
```

### Choose the Checkpoint Based on Unified Memory

| Unified Memory | Recommended Command / Model | Notes |
|---|---|---|
| **32 GB+** (tested on 128 GB M4 Max) | This recipe as-is: `unsloth/Qwen4-35B-A3B-MLX-4bit` (33 GiB) + `RadixArk/Qwen4-35B-A3B-Dflash2` (0.79 GiB) | 64 GB+ stays 100% resident in RAM; 32–48 GB works automatically via Splash's SSD PLE streaming (`--ple-memory`) |
| **32 GB+ (with vision)** | `mlx-community/Qwen4-35B-A3B-4bit` or `6bit` + `RadixArk/Qwen4-35B-A3B-Dflash2` | Includes vision encoder |
| **24 GB** | Same MLX 4-bit (with Splash SSD PLE/expert streaming) or `splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` / `:UD-IQ2_M` | Smaller GGUF leaves more headroom for long-context KV cache |

If `sw_vers` is below macOS 26 or CPU is not `arm64`, stop and inform the user that Splash 1.7.6 requires Apple Silicon and macOS 26+.

## 2. Install or Upgrade Splash (>= 1.7.6)

```bash
if ! command -v splash >/dev/null 2>&1; then
  brew tap incoai/tap
  brew install splash
else
  brew update && brew upgrade splash
fi
splash --version   # verify >= 1.7.6
```

Do **not** kill other running Splash or oMLX instances on other ports (e.g., `:8000`, `:8002`, `:8010`). If `:8012` is already in use, pick another free port via `QWEN4_PORT=<port>`.

## 3. Download Weights & DFlash2 Drafter (48 GB+ MLX Path)

```bash
mkdir -p "$HOME/.omlx/models" "$HOME/models"
hf download unsloth/Qwen4-35B-A3B-MLX-4bit --local-dir "$HOME/.omlx/models/Qwen4-35B-A3B-MLX-4bit"
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir "$HOME/models/Qwen4-35B-A3B-Dflash2"
```

*(Tip: If an older `huggingface_hub` stalls or crawls, use Splash's bundled Python under `$(brew --prefix splash)/libexec/python/bin/python3` with `huggingface_hub.snapshot_download` for full-speed Xet downloads.)*

## 4. Start & Verify the Server

```bash
./start-splash.sh start
curl -sf http://127.0.0.1:${QWEN4_PORT:-8012}/ready
curl -sf http://127.0.0.1:${QWEN4_PORT:-8012}/v1/models
```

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

Always back up `~/.pi/agent/models.json` and `~/.pi/agent/settings.json` before editing:

```bash
cp ~/.pi/agent/models.json ~/.pi/agent/models.json.bak-pre-qwen4
cp ~/.pi/agent/settings.json ~/.pi/agent/settings.json.bak-pre-qwen4
```

- Merge the `"qwen4"` object from [`pi/models-snippet.json`](pi/models-snippet.json) under `"providers"` in `~/.pi/agent/models.json` (preserving all existing providers!).
- Update `"baseUrl"` if you used a non-default `QWEN4_PORT`.
- Keep `"thinkingFormat": "openai"` and `"thinkingLevelMap"` mapping strictly to `none | low | high | xhigh` (Qwen4 rejects `medium` / `minimal` as raw efforts).
- Optionally set `"defaultProvider": "qwen4"` and `"defaultModel": "Qwen4-35B-A3B-MLX-DFlash2"` in `~/.pi/agent/settings.json`.
- Verify end-to-end with `pi --no-session -p "Reply with exactly: PI_OK" < /dev/null`.

## 6. Benchmark (Optional)

```bash
python3 bench/bench_qwen4.py
```

Writes JSON results to `results/bench-mac-splash-dflash2.json`.
