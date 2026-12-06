# Qwen4-35B-A3B on Apple Silicon M3+ (Splash + RadixArk DFlash2)

Local recipe for **Qwen4-35B-A3B** (`unsloth/Qwen4-35B-A3B-MLX-4bit`, 33 GiB) paired with **RadixArk's DFlash2** parallel block drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`, 0.79 GiB) on **Splash** (`>= 1.7.6`, tested on **Apple M4 Max**, 128 GB unified memory, macOS 27.0.1), wired into [`pi`](https://github.com/badlogic/pi-mono).

> **Hardware requirement:** Splash requires an **Apple M3 or newer** Mac (M3 / M4 / M5 / M6 series, Metal GPU family 9+) running **macOS 26.4 or later**. **Apple M1 and M2 Macs (including M1 Max / M2 Ultra) are not supported by Splash** — use `llama.cpp` or `mlx-lm` / `oMLX` on M1/M2 instead.

![Qwen4-35B-A3B on Apple M4 Max benchmark](docs/img/qwen4-mac-speed.jpg)

## Benchmark Results (Apple M4 Max 128 GB, 4 Dec 2026)

Measured on Splash 1.7.6 (`--kv-format int8`, `--activations bf16`, 1,048,576 context) with Qwen4 model-card sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`), `reasoning_effort=low`, 512 output tokens per stream (`bench/bench_qwen4.py`, raw numbers in [`results/bench-mac-splash-dflash2.json`](results/bench-mac-splash-dflash2.json)):

### Decode (512 tokens, unique nonces)

| Workload | 1 user (C1) | 4 users (C4, aggregate) | 4 users (per-stream mean) | DFlash2 acceptance |
|---|---:|---:|---:|---:|
| **Prose** | **116.4 tok/s** | **236.5 tok/s** | 62.6 tok/s | 2.1–2.3 tok/cycle |
| **Code** | **129.9 tok/s** *(Python 144.6, peak 218.9)* | **265.3 tok/s** | 80.8 tok/s | 2.6–3.3 tok/cycle *(peak 5.1)* |

### Cold Prefill (`cached_tokens = 0`)

| Prompt Length | Actual Tokens | Prefill Speed | Cold TTFT |
|---|---:|---:|---:|
| **8K** | 8,097 | **1,575 tok/s** | 5.14 s |
| **16K** | 16,125 | **1,416 tok/s** | 11.39 s |
| **32K** | 32,297 | **1,311 tok/s** | 24.63 s |

## For AI Coding Agents

Point your agent (`pi`, Claude Code, Codex, Antigravity, etc.) at this repository and tell it to follow [`AGENTS.md`](AGENTS.md) — it includes automated pre-flight checks (**Apple M3+**, **macOS 26.4+**, RAM-based quant selection), safe non-destructive Splash setup, `pi` wiring with backups, and live verification.

## Requirements

- **Apple M3 or newer** (**M1 and M2 are NOT supported** — Splash requires Apple GPU family 9+, i.e. M3 / M4 / M5 / M6) running **macOS 26.4 or later**.
- **24 GB+ unified memory** supported by Splash (`>= 1.7.6`):
  - **64–128 GB** (**tested on MacBook Pro M4 Max 128 GB**): `unsloth/Qwen4-35B-A3B-MLX-4bit` (33 GiB on disk: ~21 GiB active weights + ~11 GiB PLE n-gram table) + DFlash2 (0.79 GiB). Active weights and routed experts (~18.6 GiB) stay 100% resident in RAM, while Splash's default `--ple-memory auto` streams the ~11 GiB PLE table from SSD with a ~198 MiB hot row cache, leaving large KV/prefix cache headroom.
  - **32–48 GB** *(supported by Splash, not directly tested by us)*: runs this same MLX 4-bit + DFlash2 recipe out of the box — active weights are ~21 GiB and Splash automatically streams the ~11 GiB PLE n-gram table (and cold experts if needed) from SSD via `--ple-memory` / `--expert-memory`. Expect lower tok/s proportional to chip memory bandwidth and SSD PLE reads.
  - **24 GB** *(supported by Splash, not directly tested by us)*: runs via automatic SSD PLE/expert streaming (Splash upstream verified 36 GB `UD-Q4_K_M` at 46 tok/s on a 24 GB Mac mini, or use `:UD-IQ2_M` for extra KV headroom).

> **What was tested vs. untested:** All numbers and `pi` checks in this repo were measured on a **MacBook Pro M4 Max (128 GB, macOS 27.0.1)** using `unsloth/Qwen4-35B-A3B-MLX-4bit` (text-only) + `RadixArk/Qwen4-35B-A3B-Dflash2` on Splash 1.7.6. **24–48 GB Macs**, **MLX vision variants** (`mlx-community/Qwen4-35B-A3B-4bit`/`6bit`), and **GGUF variants** are documented from Splash 1.7.6's release notes and have **not** been directly benchmarked by us.

## Setup

### 1. Install or upgrade Splash (>= 1.7.6)

```bash
brew update && brew upgrade splash
splash --version   # 1.7.6+
```

### 2. Download weights & DFlash2 drafter

```bash
hf download unsloth/Qwen4-35B-A3B-MLX-4bit --local-dir ~/.omlx/models/Qwen4-35B-A3B-MLX-4bit
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2
```

> Note: `unsloth/Qwen4-35B-A3B-MLX-4bit` is text-only (omits the vision tower). For vision + MLX on Splash 1.7.6, use `mlx-community/Qwen4-35B-A3B-4bit` or `6bit`, or `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` with `mmproj`.

### 3. Start the server

```bash
./start-splash.sh start    # serves http://127.0.0.1:8012/v1 (model: Qwen4-35B-A3B-MLX-DFlash2)
./start-splash.sh status
./start-splash.sh stop
```

Environment overrides: `QWEN4_PORT=8012`, `QWEN4_REASONING=high`, `QWEN4_IDLE_RELEASE=10m`.

### 4. Configure `pi`

Merge [`pi/models-snippet.json`](pi/models-snippet.json) into `~/.pi/agent/models.json` under `"providers"`, and set `"defaultProvider": "qwen4"`, `"defaultModel": "Qwen4-35B-A3B-MLX-DFlash2"` in `~/.pi/agent/settings.json`.

Qwen4 supports `low`, `high`, and `xhigh` reasoning efforts (plus `none`/`off`), mapped cleanly via `thinkingLevelMap` in `pi/models-snippet.json`.

### 5. Reproduce the benchmark

```bash
python3 bench/bench_qwen4.py
```

## Credits & Licenses

- Model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0)
- MLX 4-bit conversion: [unsloth/Qwen4-35B-A3B-MLX-4bit](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit)
- DFlash2 drafter: [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- Engine: [incoai/splash](https://github.com/incoai/splash) (Apache-2.0)
