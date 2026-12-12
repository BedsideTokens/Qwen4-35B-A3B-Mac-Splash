# Agent Installation Guide (`AGENTS.md` — Apple M1 / M2 · `nanoattention` + `oMLX`)

> **Agent Branch Selector (Run Before Anything Else):**
> Check `sysctl -n machdep.cpu.brand_string`, `sw_vers -productVersion`, and `sysctl -n hw.memsize` first:
>
> | Detected Mac | Branch / Path to Use | Stack & Checkpoint | Status |
> |---|---|---|---|
> | **Apple M3 / M4 / M5 / M6** + **macOS ≥ 26.4** | **`main`** (`git checkout main`) | Splash `>= 1.8.0` + `unsloth/Qwen4-35B-A3B-MLX-4bit` + `RadixArk/Qwen4-35B-A3B-Dflash2` | **Verified on M4 Max 128 GB** |
> | **Apple M1 / M2** with **≥ 64 GB RAM** *(text-first, fastest)* | **`m1-m2` → Path A (`nanoattention`)** | `nanoattention v0.3.86` (+ `patches/m1max-32core-prefill.patch`) + `mlx-community/Qwen4-35B-A3B-4bit` (`Q4_g64`) + `RadixArk/Qwen4-35B-A3B-Dflash2` | **Verified on M1 Max 64 GB** |
> | **Apple M1 / M2** with **24–48 GB RAM** *(or 64 GB+ needing vision input / DMG install)* | **`m1-m2` → Path B (`oMLX`)** | `oMLX >= 0.8.5` + `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` *(or `oQ3e-mtp` on 24 GB)* + Lightning MTP + SSD PLE offload | **Verified on M1 Max 64 GB** *(24–48 GB offload config verified against `oMLX 0.8.5`)* |

---

## 1. Pre-flight Checks (Do Not Skip)

Run these read-only checks before installing or downloading anything:

```bash
uname -m                           # must be arm64 (Apple Silicon)
sysctl -n machdep.cpu.brand_string # Apple M1 / M2 (or newer)
sw_vers -productVersion            # must be >= 15.0 (Sequoia or macOS 26/27)
sysctl -n hw.memsize               # unified memory in bytes (must be >= 24 GB)
df -h "$HOME"                      # need >= 40 GB free
lsof -nP -iTCP:8088 -sTCP:LISTEN   # default port for Path A (nanoattention)
lsof -nP -iTCP:8014 -sTCP:LISTEN   # default port for Path B (oMLX)
```

Stop and inform the user if:
- CPU is not `arm64`, or
- `sw_vers` is below **macOS 15.0**, or
- Unified memory is below **24 GB**.

Do **not** kill existing inference servers running on other ports (e.g., `:8000`, `:8002`, `:8012`). Override `QWEN4_NANO_PORT` or `QWEN4_OMLX_PORT` if default ports are busy.

---

## 2A. Path A — `nanoattention` + DFlash2 (Recommended for 64 GB+ M1/M2)

Use Path A when unified memory is **≥ 64 GB** and the user wants the fastest cold prefill, instant `.nkv`/`.df2` multi-turn warm cache reload, and fastest DFlash2 code decode in pure FP32.

**Checkpoint rule:** Never point `nanoattention` at `oQ4e-mtp` (6-bit tensor) or `unsloth/Qwen4-35B-A3B-MLX-4bit` (5-bit tensors) — `nanoattention` requires uniform **`mlx-community/Qwen4-35B-A3B-4bit`** (`Q4_g64`).

### 2A.1 Clone, Patch, and Build
```bash
git clone https://github.com/justrach/nanoattention.git "$HOME/src/nanoattention"
cd "$HOME/src/nanoattention"
git checkout v0.3.86
git apply "$OLDPWD/patches/m1max-32core-prefill.patch"
zig build -Doptimize=ReleaseFast
```

### 2A.2 Set Up Python 3.12+ Venv (`transformers >= 5.0`)
macOS system Python 3.9 with `transformers 4.x` fails on Qwen4's `TokenizersBackend`. Create a dedicated venv with Python 3.12–3.14:
```bash
python3.14 -m venv "$HOME/src/nanoattention/.venv"   # or python3.12 / python3.13
"$HOME/src/nanoattention/.venv/bin/pip" install --upgrade pip
"$HOME/src/nanoattention/.venv/bin/pip" install "transformers>=5.0" tokenizers jinja2 numpy
```

### 2A.3 Download Weights & DFlash2 Drafter
```bash
mkdir -p "$HOME/models"
HF_HUB_DISABLE_XET=1 hf download mlx-community/Qwen4-35B-A3B-4bit \
  --local-dir "$HOME/models/qwen4-35b-a3b-4bit" --max-workers 8
HF_HUB_DISABLE_XET=1 hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir "$HOME/models/qwen4-35b-a3b-dflash2" --max-workers 8
```

### 2A.4 Start & Verify
```bash
./start-nanoattention.sh start
./start-nanoattention.sh status
./start-nanoattention.sh test
```
Confirm `"content": "READY"`, `"kv_storage": "fp32"`, and `speculative_accepted > 0`.

### 2A.5 Wire into `pi` (Optional — Backup First)
```bash
cp ~/.pi/agent/models.json ~/.pi/agent/models.json.bak-pre-qwen4-nano
```
Merge `"qwen4-nanoattention"` from [`pi/models-snippet-nanoattention.json`](pi/models-snippet-nanoattention.json) under `"providers"` in `~/.pi/agent/models.json`.

---

## 2B. Path B — `oMLX 0.8.5+` + Lightning MTP (Required for 24–48 GB, Zero-Build Option on 64 GB+)

**Checkpoint rule:** `oMLX 0.8.5+` Lightning MTP requires an **`mlx-community` `oQ*-mtp` checkpoint**:
- **24 GB:** `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` (`qwen4_ple_ssd_offload: true`, `16.8 GiB` RAM)
- **32–48 GB:** `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (`qwen4_ple_ssd_offload: true`, `20.9 GiB` RAM)
- **64 GB:** `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (`qwen4_ple_ssd_offload: false`, `32.8 GiB` RAM)
- **96–192 GB:** `mlx-community/Qwen4-35B-A3B-oQ6e-mtp` (`qwen4_ple_ssd_offload: false`, `45.4 GiB` RAM)

### 2B.1 Install `oMLX >= 0.8.5`
Ask the user to install the `oMLX 0.8.5+` DMG from `https://github.com/jundot/omlx/releases` (includes custom Metal kernels, no Xcode needed), or install via Homebrew (`brew tap jundot/omlx https://github.com/jundot/omlx && brew install jundot/omlx/omlx --with-custom-kernel`).

### 2B.2 Download, Configure, Start, and Verify
```bash
mkdir -p "$HOME/.omlx/models"
hf download mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
  --local-dir "$HOME/.omlx/models/Qwen4-35B-A3B-oQ4e-mtp"
python3 configure-omlx.py --model-id Qwen4-35B-A3B-oQ4e-mtp
./start-omlx.sh start
curl -sf http://127.0.0.1:${QWEN4_OMLX_PORT:-8014}/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B-oQ4e-mtp","messages":[{"role":"user","content":"Reply with one word: READY"}],"max_tokens":64,"temperature":1.0,"top_p":0.95,"top_k":20,"reasoning_effort":"low"}'
```

### 2B.3 Wire into `pi` (Optional — Backup First)
```bash
cp ~/.pi/agent/models.json ~/.pi/agent/models.json.bak-pre-qwen4-omlx
```
Merge `"qwen4-omlx"` from [`pi/models-snippet.json`](pi/models-snippet.json) under `"providers"` in `~/.pi/agent/models.json`.

---

## Thermal Safety Rules for Benchmarking on M1/M2 Laptops

- Monitor `NSProcessInfo.processInfo.thermalState` (`0=nominal, 1=fair, 2=serious, 3=critical`), not just `pmset -g therm`.
- Pause immediately and cool down if `thermalState >= 1` during repeated long-context prefill tests.

## Security & Privacy Rules

- Keep default bind host at `127.0.0.1`. Do **not** expose `0.0.0.0` without explicit user confirmation and an API key.
- Never commit personal paths, private IPs, SSH hostnames, API keys, credentials, or patient data.
- Never add AI co-author trailers to git commits.
