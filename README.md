# Qwen4-35B-A3B on Apple Silicon M3+ (Splash + RadixArk DFlash2)

Local recipe for **Qwen4-35B-A3B** (`unsloth/Qwen4-35B-A3B-MLX-4bit`, ~33 GiB, text + vision) paired with **RadixArk's DFlash2** parallel block drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`, 0.79 GiB) on **Splash 1.8.0** (tested on **Apple M4 Max**, 128 GB unified memory, macOS 27), wired into [`pi`](https://github.com/badlogic/pi-mono).

> **Hardware requirement & branch selection (for humans and AI agents):**
> - **Apple M3 or newer** (M3 / M4 / M5 / M6, Metal GPU family 9+) on **macOS 26.4+** → stay on **`main`** (**Splash 1.8.0 + RadixArk DFlash2 + `--strict-thinking`**, tested & verified on M4 Max 128 GB).
> - **Apple M1 or M2** (including M1 Max / M1 Ultra / M2 Max / M2 Ultra, ≥ 24 GB) or **macOS 15 Sequoia – 26.3** → switch to the **[`m1-m2` branch](https://github.com/BedsideTokens/Qwen4-35B-A3B-Mac-Splash/tree/m1-m2)** (**Hardware-verified on M1 Max 64 GB** — **`nanoattention v0.3.86` + M1 Max prefill patch + RadixArk DFlash2** on 64 GB+ and **`oMLX 0.8.5+` + Lightning MTP + SSD PLE offload** on 24–48 GB). Splash does **not** support M1/M2.

![Qwen4-35B-A3B on Apple M4 Max benchmark](docs/img/qwen4-mac-speed.jpg)

## Benchmark Results (Apple M4 Max 128 GB, Splash 1.7.7, 6 Dec 2026)

Measured on **Splash 1.7.7** (`--kv-format int8`, `--activations bf16`, `--ple-memory auto` SSD streaming with 198 MiB row cache, 1,048,576 context) with Qwen4 model-card sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`), `reasoning_effort=low`, 512 output tokens per stream (`bench/bench_qwen4.py`, raw numbers in [`results/bench-mac-splash-dflash2.json`](results/bench-mac-splash-dflash2.json)):

### Decode (512 tokens, unique nonces)

| Workload | 1 user (C1) | 4 users (C4, aggregate) | 4 users (per-stream mean) |
|---|---:|---:|---:|
| **Prose** | **105.9 tok/s** *(105.8 / 106.0)* | **227.4 tok/s** *(9.25 s wall)* | 60.2 tok/s |
| **Code** | **160.9 tok/s** *(Python 171.0, C99 150.9)* | **268.1 tok/s** *(8.06 s wall)* | 76.9 tok/s |

### Cold Prefill (`cached_tokens = 0`)

| Prompt Length | Actual Tokens | Prefill Speed | Cold TTFT |
|---|---:|---:|---:|
| **8K** | 8,025 | **1,498 tok/s** | 5.36 s |
| **16K** | 16,150 | **1,448 tok/s** | 11.15 s |
| **32K** | 32,324 | **1,203 tok/s** | 26.88 s |

## For AI Coding Agents

Point your agent (`pi`, Claude Code, Codex, Antigravity, etc.) at this repository and tell it to follow [`AGENTS.md`](AGENTS.md) — it includes automated pre-flight checks (**Apple M3+**, **macOS 26.4+**, RAM-based quant selection), safe non-destructive Splash setup, `pi` wiring with backups, and live verification.

## Requirements

- **Apple M3 or newer** (**M1 and M2 are NOT supported** — Splash requires Apple GPU family 9+, i.e. M3 / M4 / M5 / M6) running **macOS 26.4 or later**.
- **24 GB+ unified memory** supported by Splash (`>= 1.8.0`):
  - **64–128 GB** (**tested on MacBook Pro M4 Max 128 GB**): `unsloth/Qwen4-35B-A3B-MLX-4bit` (~33 GiB on disk: ~21 GiB active weights + ~11 GiB PLE n-gram table + ~0.86 GiB vision tower) + DFlash2 (0.79 GiB). Active weights and routed experts (~18.6 GiB) stay 100% resident in RAM, while Splash's default `--ple-memory auto` streams the ~11 GiB PLE table from SSD with a ~198 MiB hot row cache, leaving large KV/prefix cache headroom.
  - **32–48 GB** *(supported by Splash, not directly tested by us)*: runs this same MLX 4-bit + DFlash2 recipe out of the box — active weights are ~21 GiB and Splash automatically streams the ~11 GiB PLE n-gram table (and cold experts if needed) from SSD via `--ple-memory` / `--expert-memory`. Expect lower tok/s proportional to chip memory bandwidth and SSD PLE reads.
  - **24 GB** *(supported by Splash, not directly tested by us)*: runs via automatic SSD PLE/expert streaming (Splash upstream verified 36 GB `UD-Q4_K_M` at 46 tok/s on a 24 GB Mac mini, or use `:UD-IQ2_M` / `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` for extra KV headroom).

> **What was tested vs. untested:** Full benchmark tables were measured on a **MacBook Pro M4 Max (128 GB)** using `unsloth/Qwen4-35B-A3B-MLX-4bit` (text + vision) + `RadixArk/Qwen4-35B-A3B-Dflash2` on **Splash 1.7.7**, and live serving + DFlash2 (`146.6 tok/s`, `56.6 ms` TTFT) was verified on **Splash 1.8.0**. **24–48 GB Macs**, **`mlx-community` MLX variants** (`mlx-community/Qwen4-35B-A3B-4bit`/`6bit`), and **GGUF variants** (including Unsloth and ISTA-DASLab GSQ-RCO) are documented from Splash's release notes and have **not** been directly benchmarked by us.

## Setup

### 1. Install or upgrade Splash (>= 1.8.0)

```bash
brew update && brew upgrade splash
splash --version   # 1.8.0+
```

Splash 1.7.8+ adds `--strict-thinking` (prevents Qwen4 from ending an agent turn mid-`<think>`), vision KV spill to SSD, OpenAI API `null`/deep tool-schema fixes, and support for `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`; **Splash 1.8.0** is the current verified release.

### 2. Download weights & DFlash2 drafter

```bash
hf download unsloth/Qwen4-35B-A3B-MLX-4bit --local-dir ~/.omlx/models/Qwen4-35B-A3B-MLX-4bit
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2
```

> Note: `unsloth/Qwen4-35B-A3B-MLX-4bit` includes the vision tower (`model-vision.safetensors`, text + image + PDF in Splash). Unsloth's Dec 7 update also bundles the official updated MTP weights (`model-mtp.safetensors`) for `mlx-vlm`/`oMLX`; Splash uses RadixArk DFlash2 instead of MTP, so existing Splash downloads do not need to re-download weights.

### 3. Start the server

```bash
./start-splash.sh start    # serves http://127.0.0.1:8012/v1 (model: Qwen4-35B-A3B-MLX-DFlash2)
./start-splash.sh status
./start-splash.sh stop
```

Environment overrides: `QWEN4_PORT=8012`, `QWEN4_REASONING=high`, `QWEN4_STRICT_THINKING=1` (`--strict-thinking`, set `0` to disable), `QWEN4_IDLE_RELEASE=10m`, `QWEN4_PLE_MEMORY=auto`.

### 4. Configure `pi`

Merge [`pi/models-snippet.json`](pi/models-snippet.json) into `~/.pi/agent/models.json` under `"providers"`, and set `"defaultProvider": "qwen4"`, `"defaultModel": "Qwen4-35B-A3B-MLX-DFlash2"` in `~/.pi/agent/settings.json`.

Qwen4 supports `low`, `high`, and `xhigh` reasoning efforts (plus `none`/`off`), mapped cleanly via `thinkingLevelMap` in `pi/models-snippet.json`.

### 5. Reproduce the benchmark

```bash
python3 bench/bench_qwen4.py
```

## Credits & Licenses

> **Standing on the shoulders of giants.** Zero model weights, drafters, or inference-engine kernels are authored or hosted here — see [`CREDITS.md`](CREDITS.md) for complete acknowledgements and upstream licenses.

- **Engine:** [Inco AI — Splash](https://github.com/incoai/splash) (`1.7.8`, Apache-2.0)
- **Base model:** [Qwen Team — `Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0)
- **MLX 4-bit conversion:** [Unsloth — `unsloth/Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit)
- **DFlash2 drafter:** [RadixArk — `RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **CLI agent:** [Mario Zechner — `pi-mono`](https://github.com/badlogic/pi-mono)
