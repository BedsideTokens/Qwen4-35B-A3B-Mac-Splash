# Qwen4-35B-A3B on Apple Silicon M3+ (Splash 1.8.0 + Inco DFlash2)

Local recipe for **Qwen4-35B-A3B** (`unsloth/Qwen4-35B-A3B-MLX-4bit`, ~33 GiB, text + vision) paired with **Inco AI's fine-tuned DFlash2** parallel block drafter (`incoai/Qwen4-35B-A3B-DFlash2`, 0.79 GiB — long-context fine-tune of RadixArk's DFlash2) on **Splash 1.8.0** (tested on **Apple M4 Max**, 128 GB unified memory, macOS 27), wired into [`pi`](https://github.com/badlogic/pi-mono).

> **Hardware requirement & branch selection (for humans and AI agents):**
> - **Apple M3 or newer** (M3 / M4 / M5 / M6, Metal GPU family 9+) on **macOS 26.4+** → stay on **`main`** (**Splash 1.8.0 + `incoai/Qwen4-35B-A3B-DFlash2` + resident PLE on 96–128 GB Macs + `--strict-thinking`**, tested & verified on M4 Max 128 GB).
> - **Apple M1 or M2** (including M1 Max / M1 Ultra / M2 Max / M2 Ultra, ≥ 24 GB) or **macOS 15 Sequoia – 26.3** → switch to the **[`m1-m2` branch](https://github.com/BedsideTokens/Qwen4-35B-A3B-Mac-Splash/tree/m1-m2)** (**Hardware-verified on M1 Max 64 GB** — **`nanoattention v0.3.86` + M1 Max prefill patch + RadixArk DFlash2** on 64 GB+ and **`oMLX 0.8.5+` + Lightning MTP + SSD PLE offload** on 24–48 GB). Splash does **not** support M1/M2.

![Qwen4-35B-A3B on Apple M4 Max benchmark](docs/img/qwen4-mac-speed.jpg)

## Benchmark Results (Apple M4 Max 128 GB)

### Splash 1.8.0 Optimized Recipe (12 Dec 2026 — Inco DFlash2 + Resident PLE)

Measured on **Splash 1.8.0** (`incoai/Qwen4-35B-A3B-DFlash2`, `--ple-memory off` loading all 10.7 GiB of the PLE n-gram table into RAM, `--expert-memory off`, `--kv-format int8`, `--state-format fp32`, `--activations bf16`, `--max-memory 88G` leaving ~40 GiB for macOS/apps, `1,048,576` context; raw numbers in [`results/bench-mac-splash-1.8.0-short.json`](results/bench-mac-splash-1.8.0-short.json)):

| Test (C1, 256 output tokens / cold prefill) | Splash 1.8.0 Baseline *(RadixArk, `ple=auto`)* | **Splash 1.8.0 Optimized** *(Inco draft, `ple=off` RAM)* | Delta |
|---|---:|---:|---:|
| **Decode Prose (greedy `T=0.0`)** | 142.9 tok/s *(3.1 tok/cyc)* | **174.4 tok/s** *(3.2 tok/cyc)* | **+22.0%** |
| **Decode Code (greedy `T=0.0`, cold start)** | 164.4 tok/s *(RadixArk + `ple=off`)* | **207.9 tok/s** *(4.0 tok/cyc)* | **+26.5%** |
| **Decode Prose (sampled `T=1.0, top_p=0.95, top_k=20`)** | 105.9 tok/s *(1.7.7, 512t)* | **119.4 tok/s** *(256t)* | **+12.7%** |
| **Decode Code (sampled `T=1.0, top_p=0.95, top_k=20`)** | — | **140.6 tok/s** *(256t short burst)* | — |
| **Cold Prefill 4K (`cached=0`)** | 1,809.9 tok/s *(2.16 s)* | **1,941.3 tok/s** *(2.10 s)* | **+7.3%** |
| **Cold Prefill 8K (`cached=0`)** | 1,795.4 tok/s *(4.33 s)* | **1,827.1 tok/s** *(4.40 s)* | **+1.8%** *(+22.0% vs 1.7.7)* |
| **1-lane step cost (`8:8` / `16:16`)** | 18.23 / 22.85 ms | **17.68 / 22.64 ms** | -3.0% / -0.9% |
| **Fixed RAM / KV Capacity** | 24.70 GiB / 8.19M tok *(110G auto)* | **35.22 GiB / 5.07M tok** *(capped at 88G)* | 0 SSD PLE I/O |

> **Apple M4 Max (Apple9) tuning notes:**
> - **`--ple-memory off` on 96–128 GB Macs:** MLX checkpoints store PLE codes, scales, and biases in separate planes, so streamed PLE (`--ple-memory auto`) incurs up to 3 uncached SSD reads per missing n-gram row. Pinning all 10.7 GiB in RAM removes SSD stalls completely while keeping ~5.07M INT8 KV slots (~5× the 1M context window) inside `--max-memory 88G` (~40 GiB guaranteed free for macOS/apps).
> - **Keep `--kv-format int8` + `--state-format fp32` on M4 (Apple9):** Tested `--kv-format nvfp4` and `--state-format bf16` on M4 Max — both lowered speculative acceptance (`4.0 → 3.3–3.4` tok/cycle) and slightly slowed 4K/8K cold prefill (`1,886 / 1,761` tok/s) because Apple9 lacks hardware FP4 instructions. Reserve `--kv-format nvfp4` for memory-constrained Macs (24–48 GB) where 1.7× KV capacity matters more.
> - **`--activations bf16`:** Splash automatically keeps Apple9 on bf16 activations (int8 matmul is M5/Apple10+ only).

### Earlier Full-Matrix Reference (Splash 1.7.7, 6 Dec 2026, C1 / C4 & 8K–32K)

Measured on **Splash 1.7.7** (`--kv-format int8`, `--activations bf16`, `--ple-memory auto` SSD streaming with 198 MiB row cache, `RadixArk/Qwen4-35B-A3B-Dflash2`, 1,048,576 context) with Qwen4 model-card sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`), `reasoning_effort=low`, 512 output tokens per stream (`bench/bench_qwen4.py`, raw numbers in [`results/bench-mac-splash-dflash2.json`](results/bench-mac-splash-dflash2.json)):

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
  - **96–128 GB** (**tested on MacBook Pro M4 Max 128 GB**): `unsloth/Qwen4-35B-A3B-MLX-4bit` (~33 GiB on disk: ~21 GiB active weights + ~10.7 GiB PLE n-gram table + ~0.86 GiB vision tower) + `incoai/Qwen4-35B-A3B-DFlash2` (0.79 GiB). `start-splash.sh` automatically sets `--ple-memory off --expert-memory off --max-memory 88G`, pinning 100% of weights, routed experts, and the full PLE n-gram table in RAM (~35.2 GiB fixed, ~5.07M INT8 KV slots) while reserving ~40 GiB for macOS and desktop apps.
  - **32–64 GB** *(supported by Splash, not directly tested by us)*: runs this same MLX 4-bit + DFlash2 recipe out of the box — `start-splash.sh` keeps `--ple-memory auto --expert-memory auto`, streaming the ~10.7 GiB PLE table (and cold experts on 32 GB) from SSD. On 48–64 GB Macs you can also try `--ple-file-cache on` (uses 1.28 GiB of macOS file cache for MLX PLE scales/biases to cut SSD reads from 3 to 1 per row) or `--kv-format nvfp4` for 1.7× KV capacity.
  - **24 GB** *(supported by Splash, not directly tested by us)*: runs via automatic SSD PLE/expert streaming (Splash upstream verified 36 GB `UD-Q4_K_M` at 46 tok/s on a 24 GB Mac mini, or use `:UD-IQ2_M` / `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` for extra KV headroom).

> **What was tested vs. untested:** Short C1 greedy/sampled decode & 4K/8K cold prefill benchmarks were measured on a **MacBook Pro M4 Max (128 GB, macOS 27.0.1)** using `unsloth/Qwen4-35B-A3B-MLX-4bit` (text + vision) + `incoai/Qwen4-35B-A3B-DFlash2` on **Splash 1.8.0** (`--ple-memory off --expert-memory off --kv-format int8 --state-format fp32 --max-memory 88G`), and full C1/C4 + 8K–32K matrices were measured on **Splash 1.7.7**. **24–64 GB Macs**, **`mlx-community` MLX variants** (`mlx-community/Qwen4-35B-A3B-4bit`/`6bit`), and **GGUF variants** (including Unsloth and ISTA-DASLab GSQ-RCO) are documented from Splash's release notes and have **not** been directly benchmarked by us.

## Setup

### 1. Install or upgrade Splash (>= 1.8.0)

```bash
brew update && brew upgrade splash
splash --version   # 1.8.0+
```

Splash 1.8.0 ships Inco AI's fine-tuned `incoai/Qwen4-35B-A3B-DFlash2` default draft (+14–16.5% agent decode speedup), faster short-prefill tiles on M3/M4, zero lost cached states in long multi-turn chats, `--ple-file-cache on`, `--kv-format nvfp4`, and `--strict-thinking` (prevents Qwen4 from ending an agent turn mid-`<think>`).

### 2. Download weights & DFlash2 drafter

```bash
hf download unsloth/Qwen4-35B-A3B-MLX-4bit --local-dir ~/.omlx/models/Qwen4-35B-A3B-MLX-4bit
hf download incoai/Qwen4-35B-A3B-DFlash2 --local-dir ~/models/Qwen4-35B-A3B-DFlash2-incoai
```

> Note: `unsloth/Qwen4-35B-A3B-MLX-4bit` includes the vision tower (`model-vision.safetensors`, text + image + PDF in Splash). `start-splash.sh` automatically prefers `~/models/Qwen4-35B-A3B-DFlash2-incoai` and falls back to `~/models/Qwen4-35B-A3B-Dflash2` (RadixArk) if only the older draft is present.

### 3. Start the server

```bash
./start-splash.sh start    # serves http://127.0.0.1:8012/v1 (model: Qwen4-35B-A3B-MLX-DFlash2)
./start-splash.sh status
./start-splash.sh stop
```

Environment overrides:
- `QWEN4_PORT=8012`
- `QWEN4_REASONING=high`, `QWEN4_STRICT_THINKING=1` (`--strict-thinking`, set `0` to disable)
- `QWEN4_PLE_MEMORY` (auto-defaults to `off` on `>= 96 GB` Macs, `auto` below 96 GB)
- `QWEN4_EXPERT_MEMORY` (auto-defaults to `off` on `>= 96 GB` Macs, `auto` below 96 GB)
- `QWEN4_MAX_MEMORY` (auto-defaults to `88G` on `>= 96 GB` Macs, Splash `auto` below 96 GB)
- `QWEN4_KV_FORMAT=int8`, `QWEN4_STATE_FORMAT=fp32`, `QWEN4_IDLE_RELEASE=20m`
- `QWEN4_MODEL_DIR`, `QWEN4_DRAFT_DIR`

### 4. Configure `pi`

Merge [`pi/models-snippet.json`](pi/models-snippet.json) into `~/.pi/agent/models.json` under `"providers"`, and set `"defaultProvider": "qwen4"`, `"defaultModel": "Qwen4-35B-A3B-MLX-DFlash2"` in `~/.pi/agent/settings.json`.

Qwen4 supports `low`, `high`, and `xhigh` reasoning efforts (plus `none`/`off`), mapped cleanly via `thinkingLevelMap` in `pi/models-snippet.json`.

### 5. Reproduce the benchmark

```bash
python3 bench/bench_qwen4.py
```

## Credits & Licenses

> **Standing on the shoulders of giants.** Zero model weights, drafters, or inference-engine kernels are authored or hosted here — see [`CREDITS.md`](CREDITS.md) for complete acknowledgements and upstream licenses.

- **Engine & fine-tuned DFlash2 drafter:** [Inco AI — Splash](https://github.com/incoai/splash) (`1.8.0`, Apache-2.0) & [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) (Apache-2.0)
- **Base model:** [Qwen Team — `Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0)
- **MLX 4-bit conversion:** [Unsloth — `unsloth/Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit)
- **Original DFlash2 drafter:** [RadixArk — `RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **CLI agent:** [Mario Zechner — `pi-mono`](https://github.com/badlogic/pi-mono)
