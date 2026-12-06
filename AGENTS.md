# Agent Installation Guide (`AGENTS.md` — Apple M1 / M2 · oMLX 0.8.5+)

If a user points you to this branch (`m1-m2`) and asks you to install or run **Qwen4-35B-A3B** with **oMLX + Lightning MTP** on an **Apple M1 or M2 Mac (24 GB+ unified memory)**, follow this procedure step by step.

> **Branch note:** If the Mac is **Apple M3 or newer** running **macOS 26.4+**, you may also mention the [`main`](https://github.com/BedsideTokens/Qwen4-35B-A3B-Mac-Splash/tree/main) Splash + DFlash2 branch, though oMLX works on M1–M5 as well.

## 1. Pre-flight Checks (Do Not Skip)

Run these read-only checks before installing or downloading anything:

```bash
uname -m                           # must be arm64 (Apple Silicon)
sysctl -n machdep.cpu.brand_string # Apple M1 / M2 (or newer)
sw_vers -productVersion            # must be >= 15.0 (Sequoia or macOS 26/27)
sysctl -n hw.memsize               # unified memory in bytes (must be >= 24 GB)
df -h "$HOME"                      # need >= 40 GB free (oQ3e: 29 GiB, oQ4e: 33 GiB, oQ6e: 45 GiB)
lsof -nP -iTCP:8014 -sTCP:LISTEN   # check if default port 8014 is free
```

Stop and inform the user if:
- CPU is not `arm64`, or
- `sw_vers` is below **macOS 15.0**, or
- Unified memory is below **24 GB** (even `oQ3e-mtp` with SSD PLE offload requires `16.8 GiB` for weights alone before macOS + KV cache).

### Choose Checkpoint & SSD PLE Offload by Unified Memory

| Unified Memory | Hugging Face Repo | Local Directory (`~/.omlx/models/...`) | `qwen4_ple_ssd_offload` | Weights in RAM |
|---|---|---|---|---:|
| **24 GB** | `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` | `Qwen4-35B-A3B-oQ3e-mtp` | **`true`** *(required)* | **16.8 GiB** |
| **32–48 GB** | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | `Qwen4-35B-A3B-oQ4e-mtp` | **`true`** *(required on 32–48 GB)* | **20.9 GiB** |
| **64 GB** | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | `Qwen4-35B-A3B-oQ4e-mtp` | `false` *(or `true` for huge KV)* | **32.8 GiB** *(20.9 GiB offloaded)* |
| **96–192 GB** | `mlx-community/Qwen4-35B-A3B-oQ6e-mtp` | `Qwen4-35B-A3B-oQ6e-mtp` | `false` | **45.4 GiB** |

## 2. Install or Verify oMLX (`>= 0.8.5`)

Check if `omlx` is already installed:

```bash
omlx --version   # must be >= 0.8.5
```

If missing or older than `0.8.5`:
- **Recommended (includes native custom Metal kernels with no Xcode needed):** Ask the user to install the `oMLX 0.8.5+` DMG from `https://github.com/jundot/omlx/releases` (`oMLX-0.8.5-macos15-sequoia.dmg` on macOS 15 or `oMLX-0.8.5-macos26-27.dmg` on macOS 26/27) and launch it once so `~/.omlx/bin/omlx` is installed.
- **CLI alternative (if full Xcode is installed):**
  ```bash
  brew tap jundot/omlx https://github.com/jundot/omlx
  brew install jundot/omlx/omlx --with-custom-kernel
  ```

Do **not** kill other running oMLX or Splash instances on other ports (e.g., `:8000`, `:8002`, `:8012`). If `:8014` is in use, pass `QWEN4_OMLX_PORT=<port>`.

## 3. Download the Selected `oQ*-mtp` Checkpoint

Example for 32–64 GB (`oQ4e-mtp`; swap to `oQ3e-mtp` on 24 GB or `oQ6e-mtp` on 96 GB+):

```bash
mkdir -p "$HOME/.omlx/models"
hf download mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
  --local-dir "$HOME/.omlx/models/Qwen4-35B-A3B-oQ4e-mtp"
```

## 4. Configure `~/.omlx/model_settings.json` (With Automatic Backup)

Run the bundled helper script (it backs up `~/.omlx/model_settings.json` before merging and auto-enables `trust_remote_code`, `mtp_enabled`, `vlm_mtp_enabled`, `qwen4_ple_ssd_offload` for `< 60 GB`, `activation_fp16_enabled` for M1/M2, `a8_prefill_min_tokens: 128`, and official sampling `T=1.0, top_p=0.95, top_k=20`):

```bash
python3 configure-omlx.py --model-id Qwen4-35B-A3B-oQ4e-mtp   # or oQ3e-mtp / oQ6e-mtp
```

Verify the entry looks right first with `--dry-run` if desired.

## 5. Start & Verify the Server

```bash
./start-omlx.sh start
curl -sf http://127.0.0.1:${QWEN4_OMLX_PORT:-8014}/v1/models
```

Run a live completion test (swap `"model"` if you installed `oQ3e-mtp` or `oQ6e-mtp`):

```bash
curl -sf http://127.0.0.1:${QWEN4_OMLX_PORT:-8014}/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-oQ4e-mtp",
    "messages": [{"role": "user", "content": "Reply with one word: READY"}],
    "max_tokens": 64,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "reasoning_effort": "low"
  }'
```

Confirm `"READY"` is returned cleanly and check `logs/omlx-serve.log` to verify Lightning MTP and (on `< 64 GB` Macs) SSD PLE offload activated cleanly without OOM warnings.

## 6. Wire into `pi` (Optional — Ask or Backup First)

Always back up `~/.pi/agent/models.json` and `~/.pi/agent/settings.json` before editing:

```bash
cp ~/.pi/agent/models.json ~/.pi/agent/models.json.bak-pre-qwen4-omlx
cp ~/.pi/agent/settings.json ~/.pi/agent/settings.json.bak-pre-qwen4-omlx
```

- Merge `"qwen4-omlx"` from [`pi/models-snippet.json`](pi/models-snippet.json) under `"providers"` in `~/.pi/agent/models.json` (preserving all existing providers!).
- Update `"id"` to match your downloaded directory (`Qwen4-35B-A3B-oQ3e-mtp`, `Qwen4-35B-A3B-oQ4e-mtp`, or `Qwen4-35B-A3B-oQ6e-mtp`) and `"baseUrl"` if using a custom port.
- Keep `"thinkingLevelMap"` mapping strictly to `none | low | high | xhigh`.

## 7. Benchmark (Optional)

```bash
python3 bench/bench_qwen4.py
```

Writes JSON results to `results/bench-mac-omlx-mtp.json`.

## Security & Privacy Rules

- Keep default bind host at `127.0.0.1`. Do **not** expose `0.0.0.0` without explicit user confirmation and `--api-key`.
- Never commit personal paths, private IPs, SSH hostnames, API keys, credentials, or patient data.
- Never add AI co-author trailers to git commits.
