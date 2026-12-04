# Qwen4-35B-A3B on Apple Silicon (Splash 1.7.6 + RadixArk DFlash2)

Local recipe for **Qwen4-35B-A3B** (`unsloth/Qwen4-35B-A3B-MLX-4bit`, 33 GiB) paired with **RadixArk's DFlash2** parallel block drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`, 0.79 GiB) on **Splash 1.7.6** for Apple Silicon (tested on MacBook Pro M4 Max, 128 GB unified memory, macOS 27.0.1), wired into [`pi`](https://github.com/badlogic/pi-mono).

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

## Benchmark Results (Apple M4 Pro 48 GB, SSD PLE Streaming, 4 Dec 2026)

Measured on a **MacBook Pro M4 Pro (14-core CPU, 20-core GPU, 48 GB unified memory, 273 GB/s bandwidth, macOS 27.2.1)** running Splash 1.7.6 (`--language-only --ple-memory 2G --kv-format int8 --activations bf16 --persistent-cache --idle-release 10m`) with `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (4.8 bpw mixed precision, weights & 12 GiB PLE n-gram table stored on an external Samsung 990 EVO Plus 2 TB NVMe over USB 3.2 Gen 2 10 Gbps UASP, `tokenizer.json` symlinked from `mlx-community/Qwen4-35B-A3B-4bit`; see [incoai/splash#970](https://github.com/incoai/splash/issues/970)) + `RadixArk/Qwen4-35B-A3B-Dflash2`, same `bench/bench_qwen4.py` settings (raw numbers in [`results/bench-mac-m4pro-48gb-splash-dflash2.json`](results/bench-mac-m4pro-48gb-splash-dflash2.json)):

### Decode (512 tokens, unique nonces)

| Workload | 1 user (C1) | 4 users (C4, aggregate) | 4 users (per-stream mean) | DFlash2 acceptance |
|---|---:|---:|---:|---:|
| **Prose** | **36.9 tok/s** *(48.1 / 25.7)* | **93.2 tok/s** *(22.43 s wall)* | 24.0 tok/s | 1.9–2.2 tok/cycle |
| **Code** | **65.2 tok/s** *(Python 71.0, C99 59.4)* | **130.9 tok/s** *(16.08 s wall)* | 39.1 tok/s | 2.4–3.7 tok/cycle |

### Cold Prefill (`cached_tokens = 0`)

| Prompt Length | Actual Tokens | Prefill Speed | Cold TTFT |
|---|---:|---:|---:|
| **8K** | 8,135 | **873.9 tok/s** | 9.31 s |
| **16K** | 16,166 | **871.5 tok/s** | 18.55 s |
| **32K** | 32,364 | **843.2 tok/s** | 38.38 s |

> **48 GB tuning note (`--ple-memory 2G` vs `4G`):** Keep `--ple-memory 2G` on 48 GB Macs for concurrent workloads. Raising it to `--ple-memory 4G` consumed the Metal headroom Splash needed for concurrent 135 MiB recurrent state buffers and serialized `C=4` (doubling wall time from **16.08 s** to **35.65 s** on Code C4 and **22.43 s** to **47.94 s** on Prose C4). With `--ple-memory 2G`, all 4 lanes run truly concurrently (~49.3% of the M4 Max 128 GB C4 code throughput at 50% of its memory bandwidth) and `--idle-release 10m` cleanly frees weights back to ~77% free system memory between sessions.

## For AI Coding Agents

Point your agent (`pi`, Claude Code, Codex, Antigravity, etc.) at this repository and tell it to follow [`AGENTS.md`](AGENTS.md) — it includes automated pre-flight checks (Apple Silicon, macOS 26+, RAM-based quant selection), safe non-destructive Splash 1.7.6 setup, `pi` wiring with backups, and live verification.

## Requirements

- **Apple Silicon Mac** (M-series, `arm64`) running **macOS 26 or newer** (required by Splash 1.7.6).
- **24 GB+ unified memory** supported by Splash 1.7.6:
  - **64–128 GB** (**tested on MacBook Pro M4 Max 128 GB**): `unsloth/Qwen4-35B-A3B-MLX-4bit` (33 GiB on disk: ~21 GiB active weights + ~12 GiB PLE n-gram table) + DFlash2 (0.79 GiB) stay 100% resident in RAM with large KV/prefix cache headroom.
  - **32–48 GB** (**48 GB verified on MacBook Pro M4 Pro 48 GB**, see table above; 32 GB untested): runs MLX 4-bit / `oQ4e` + DFlash2 cleanly with `--ple-memory 2G` streaming the ~12 GiB PLE n-gram table from SSD (even over an external USB 3.2 Gen 2 10 Gbps NVMe drive), reaching **130.9 tok/s aggregate on Code C4**.
  - **24 GB** *(supported by Splash 1.7.6, not directly tested by us)*: runs via automatic SSD PLE/expert streaming (Splash upstream verified 36 GB `UD-Q4_K_M` at 46 tok/s on a 24 GB Mac mini, or use `:UD-IQ2_M` for extra KV headroom).

> **What was tested vs. untested:** Primary numbers and `pi` checks in this repo were measured on a **MacBook Pro M4 Max (128 GB, macOS 27.0.1)** (`unsloth/Qwen4-35B-A3B-MLX-4bit` + `RadixArk/Qwen4-35B-A3B-Dflash2`), with a community-verified **MacBook Pro M4 Pro (48 GB, macOS 27.2.1)** run using SSD PLE streaming (`--ple-memory 2G`). **24–32 GB Macs**, **MLX vision variants** (`mlx-community/Qwen4-35B-A3B-4bit`/`6bit`), and **GGUF variants** are documented from Splash 1.7.6's release notes and have **not** been directly benchmarked here.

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
