# Qwen4-35B-A3B on Apple M1 / M2 Macs — Draft & Experimental (oMLX 0.8.5+ · `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` · ≥ 24 GB)

> [!WARNING]
> **Draft & Experimental Branch:** This `m1-m2` branch is a **draft, experimental** recipe for Apple M1 and M2 Macs (≥ 24 GB unified memory). While the `oMLX 0.8.5` flags, `~/.omlx/model_settings.json` schema, and `mlx-community` `oQ*-mtp` checkpoint requirements were verified against `oMLX 0.8.5`, **this branch has not yet been directly run or benchmarked on physical M1/M2 hardware** (our test Mac is an M4 Max). Expect potential tuning tweaks and please share feedback or benchmarks via issues/PRs.

Local recipe for running **Qwen4-35B-A3B** (vision + language + bundled **2B MTP** speculative head) on **Apple M1 and M2 Macs with 24 GB+ unified memory** using **[oMLX](https://github.com/jundot/omlx) (`>= 0.8.5`)** with **`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`** (and `oQ3e-mtp` fallback for 24 GB), **Lightning MTP**, **Float16 Activations**, and **SSD N-gram PLE Offload**.

> **Agent & User Branch Selection by Chip:**
> - **Apple M3 / M4 / M5 / M6** on **macOS 26.4+** → use the **[`main` branch](https://github.com/BedsideTokens/Qwen4-35B-A3B-Mac-Splash/tree/main)** (**Splash 1.7.7 + RadixArk DFlash2**, tested & verified).
> - **Apple M1 / M2** (any variant, ≥ 24 GB) or **macOS 15 Sequoia – 26.3** → stay on **`m1-m2`** (**Draft & Experimental** — **oMLX 0.8.5+ + `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`**; Splash does **not** support M1/M2).

## Why `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` for oMLX?

Unlike Splash (which pairs `unsloth/Qwen4-35B-A3B-MLX-4bit` with an external DFlash2 drafter), **oMLX `0.8.5+` requires an `oQ*-mtp` checkpoint such as [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp)** to unlock **Lightning MTP** speculative decoding, vision input, and **SSD N-gram PLE Offload** cleanly out of the box (with `trust_remote_code: true` enabled).

## Choose Your Checkpoint by Unified Memory

All recommended checkpoints are official `mlx-community` **oQ mixed-precision + MTP** builds (language backbone + vision encoder + 20B n-gram PLE table + 2B MTP speculative module, Apache-2.0):

| Mac Unified Memory (M1 / M2) | Recommended Checkpoint | Disk Size | RAM with SSD PLE Offload (`qwen4_ple_ssd_offload: true`) | RAM with PLE in Memory | Recommended Setting |
|---|---|---:|---:|---:|---|
| **32–48 GB** *(e.g. M1 Max / M2 Max 32 GB)* | **[`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp)** *(primary oMLX checkpoint, 4.80 bpw backbone)* | 32.80 GiB | **20.9 GiB** *(22.4 GB)* | 32.8 GiB *(won't fit on 32 GB)* | **SSD PLE Offload ON** (leaves ~10–11 GiB on 32 GB) |
| **24 GB** *(e.g. M2 24 GB)* | **[`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp)** *(24 GB safe fallback, 3.81 bpw backbone)* | 28.74 GiB | **16.8 GiB** *(18.1 GB)* | 28.7 GiB *(won't fit)* | **SSD PLE Offload ON** (`--memory-guard balanced`; `oQ4e-mtp` at 20.9 GiB is too tight on 24 GB once macOS + KV are added) |
| **64 GB** *(e.g. M1 Max / M2 Max 64 GB)* | **[`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp)** *(primary oMLX checkpoint)* | 32.80 GiB | 20.9 GiB | **32.8 GiB** | **PLE in RAM** (or SSD offload ON for huge KV headroom / `oQ6e-mtp` at 28.7 GiB) |
| **96–192 GB** *(e.g. M1 Ultra / M2 Ultra)* | **[`mlx-community/Qwen4-35B-A3B-oQ6e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ6e-mtp)** *(or `oQ4e-mtp` / `oQ8e-mtp`)* | 45.38 GiB | 28.7 GiB | **45.4 GiB** | **PLE in RAM** |

> **What is verified vs. hardware-untested:** All `oMLX 0.8.5` CLI flags, `~/.omlx/model_settings.json` keys (`trust_remote_code`, `mtp_enabled`, `vlm_mtp_enabled`, `qwen4_ple_ssd_offload`, `activation_fp16_enabled`, `a8_prefill_min_tokens`), and checkpoint footprints above were verified directly against `oMLX 0.8.5` (`jundot/omlx#5921`) and Hugging Face model manifests. Because our local test Mac is an M4 Max, **real-world tok/s on M1/M2 hardware has not been directly measured by us** — PRs with `bench/bench_qwen4.py` results from M1/M2 Macs (24–192 GB) are warmly welcome!

## For AI Coding Agents

Point your agent (`pi`, Claude Code, Codex, Antigravity, etc.) at this branch (`m1-m2`) and tell it to follow [`AGENTS.md`](AGENTS.md) — it checks `arm64`, macOS 15+, and unified memory, picks the right `oQ*-mtp` checkpoint automatically, installs `oMLX >= 0.8.5`, safely merges `~/.omlx/model_settings.json` with a backup, starts the server on `127.0.0.1:8014`, and verifies live MTP + reasoning output.

## Requirements

- **Apple Silicon Mac**: **M1 / M2** (also works on M3 / M4 / M5 — M3+ users who want DFlash2 + Metal family-9 kernels can use the [`main`](https://github.com/BedsideTokens/Qwen4-35B-A3B-Mac-Splash/tree/main) Splash branch instead).
- **macOS 15.0 (Sequoia) or later** (supports macOS 15 Sequoia and macOS 26 / 27).
- **Unified memory**: **24 GB minimum** (`oQ3e-mtp` + SSD PLE offload = `16.8 GiB` resident weights).
- **Disk space**: **≥ 40 GB free** on fast internal SSD (especially important when SSD PLE offload + paged SSD KV cache are active).

## Setup

### 1. Install oMLX (`>= 0.8.5`)

**Option A — macOS App (recommended; bundles native custom Metal kernels automatically):**
Download the DMG for your macOS version from [jundot/omlx Releases](https://github.com/jundot/omlx/releases):
- **macOS 15 Sequoia**: `oMLX-0.8.5-macos15-sequoia.dmg`
- **macOS 26 / 27**: `oMLX-0.8.5-macos26-27.dmg`

Drag `oMLX.app` to `/Applications` and launch it once — it installs the `~/.omlx/bin/omlx` CLI shim automatically.

**Option B — Homebrew CLI:**
```bash
brew tap jundot/omlx https://github.com/jundot/omlx
brew install jundot/omlx/omlx --with-custom-kernel   # requires full Xcode
omlx --version   # verify >= 0.8.5
```

### 2. Download the matching `oQ*-mtp` checkpoint

Pick the checkpoint for your Mac's unified memory:

```bash
mkdir -p ~/.omlx/models

# 24 GB Macs (16.8 GiB RAM with SSD PLE offload):
hf download mlx-community/Qwen4-35B-A3B-oQ3e-mtp --local-dir ~/.omlx/models/Qwen4-35B-A3B-oQ3e-mtp

# 32–64 GB Macs (20.9 GiB RAM with SSD PLE offload; 32.8 GiB full in RAM on 64 GB):
hf download mlx-community/Qwen4-35B-A3B-oQ4e-mtp --local-dir ~/.omlx/models/Qwen4-35B-A3B-oQ4e-mtp

# 96–192 GB Macs (28.7 GiB with SSD offload; 45.4 GiB full in RAM):
hf download mlx-community/Qwen4-35B-A3B-oQ6e-mtp --local-dir ~/.omlx/models/Qwen4-35B-A3B-oQ6e-mtp
```

### 3. Configure `oMLX` for Qwen4 + Lightning MTP + M1/M2

Run [`configure-omlx.py`](configure-omlx.py) — it backs up `~/.omlx/model_settings.json` and merges the required Qwen4 M1/M2 settings without touching your other models:

```bash
python3 configure-omlx.py   # auto-detects RAM & M1/M2 chip
# Or specify your downloaded directory explicitly:
# python3 configure-omlx.py --model-id Qwen4-35B-A3B-oQ3e-mtp --ple-offload on --fp16-act on
```

What this enables automatically:
- `"trust_remote_code": true` *(required — Qwen4's tokenizer and chat template execute Python code shipped in the checkpoint)*
- `"mtp_enabled": true` & `"vlm_mtp_enabled": true` *(Lightning MTP speculative decoding using the bundled 2B MTP head)*
- `"qwen4_ple_ssd_offload": true` on `< 64 GB` Macs *(keeps the 12.8 GB n-gram table on SSD)*
- `"activation_fp16_enabled": true` on Apple M1/M2 *(unlocks faster M1/M2 Float16 expert kernels in oMLX 0.8.4+)*
- `"a8_prefill_min_tokens": 128` *(INT8 Activation Prefill)*
- Official Qwen4 sampling (`temperature: 1.0`, `top_p: 0.95`, `top_k: 20`)

### 4. Start the server

If you use the **oMLX macOS menu-bar app**, simply click **Reload / Restart** in the menu bar after Step 3 (default port `8000`).

Or run the headless CLI launcher on loopback port `8014` (won't collide with any existing `:8000` or `:8012` server):

```bash
./start-omlx.sh start    # serves http://127.0.0.1:8014/v1
./start-omlx.sh status
./start-omlx.sh stop
```

Environment overrides: `QWEN4_OMLX_PORT=8014`, `QWEN4_MEMORY_GUARD=balanced` (`safe|balanced|aggressive`), `QWEN4_MAX_CONCURRENT=4`.

### 5. Configure `pi`

Merge [`pi/models-snippet.json`](pi/models-snippet.json) into `~/.pi/agent/models.json` under `"providers"`, updating `"id"` to match your downloaded folder (`Qwen4-35B-A3B-oQ3e-mtp`, `Qwen4-35B-A3B-oQ4e-mtp`, or `Qwen4-35B-A3B-oQ6e-mtp`) and `"baseUrl"` if you use port `8000` (oMLX app) instead of `8014`.

### 6. Benchmark on your M1 / M2 Mac

```bash
python3 bench/bench_qwen4.py
```

Writes JSON results to `results/bench-mac-omlx-mtp.json`.

## Credits & Licenses

> **Standing on the shoulders of giants.** Zero model weights, drafters, or inference-engine kernels are authored or hosted here — see [`CREDITS.md`](CREDITS.md) for complete acknowledgements and upstream licenses.

- **Engine & oQ quantization:** [Jun Kim (`jundot`) & oMLX contributors — `jundot/omlx`](https://github.com/jundot/omlx) (`0.8.5`, Apache-2.0)
- **Base model:** [Qwen Team — `Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0)
- **oQ + MTP MLX checkpoints:** [`mlx-community`](https://huggingface.co/mlx-community) (`Qwen4-35B-A3B-oQ3e-mtp`, `oQ4e-mtp`, `oQ6e-mtp`, `oQ8e-mtp`)
- **Framework & CLI agent:** [Apple MLX](https://github.com/ml-explore/mlx) · [Mario Zechner — `pi-mono`](https://github.com/badlogic/pi-mono)
