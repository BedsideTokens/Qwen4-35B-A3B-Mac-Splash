# Qwen4-35B-A3B on Apple Silicon M3+ (Splash 1.9.0 + Inco DFlash2)

Local recipe for **Qwen4-35B-A3B** (`unsloth/Qwen4-35B-A3B-MLX-4bit`, ~33 GiB, text + vision) paired with **Inco AI's fine-tuned DFlash2** parallel block drafter (`incoai/Qwen4-35B-A3B-DFlash2`, 0.79 GiB — long-context fine-tune of RadixArk's DFlash2) on **Splash 1.9.0** (tested on **Apple M4 Max**, 128 GB unified memory, macOS 27), wired into [`pi`](https://github.com/badlogic/pi-mono).

> **Hardware requirement & branch selection (for humans and AI agents):**
> - **Apple M3 or newer** (M3 / M4 / M5 / M6, Metal GPU family 9+) on **macOS 26.4+** → stay on **`main`** (**Splash 1.9.0 + `incoai/Qwen4-35B-A3B-DFlash2` + resident PLE on 96–128 GB Macs + `--strict-thinking on`**, tested & verified on M4 Max 128 GB).
> - **Apple M1 or M2** (including M1 Max / M1 Ultra / M2 Max / M2 Ultra, ≥ 24 GB) or **macOS 15 Sequoia – 26.3** → switch to the **[`m1-m2` branch](https://github.com/BedsideTokens/Qwen4-35B-A3B-Mac-Splash/tree/m1-m2)** (**Hardware-verified on M1 Max 64 GB** — **`nanoattention v0.3.86` + M1 Max prefill patch + RadixArk DFlash2** on 64 GB+ and **`oMLX 0.8.5+` + Lightning MTP + SSD PLE offload** on 24–48 GB). Splash does **not** support M1/M2.

## What's New in Splash `1.9.0` (vs `1.8.0`)

Upgrading from Splash `1.8.0` through `1.8.1`, `1.8.2`, and `1.9.0` brings major Qwen4-35B-A3B speed, concurrency, and memory upgrades on Apple Silicon:
- **Faster decode & lower step latency (`1.8.1` + `1.9.0`):** On Apple M4 Max (40 GPU cores, Apple9), 1-lane decode step costs fell **-9.3%** at `8:8` (`17.68 → 16.04 ms`) and **-8.3%** at `16:16` (`22.64 → 20.77 ms`), with less batched-decode padding on M3/M4 GPUs.
- **Faster prefill & sparse attention (`1.9.0`):** 32K cold prefill on M4 Max jumped **+20.4%** vs `1.7.7` (`1,202.5 → 1,448.2 tok/s`), with ~30% less GPU time on short prompts and faster long-context sparse attention.
- **Up to 64 concurrent requests (`1.9.0`):** Concurrency cap increased from 8 to 64 (`--max-concurrent-requests`), with `--decode-gap` (default 500 ms) splitting long prompts to keep concurrent streams smooth and **-90%** host batch-prep overhead at 204K context (`1.8.2`).
- **Smarter cache, SSD spill & tiny idle footprint (`1.8.1`–`1.9.0`):** Active streams keep KV priority while recent conversation states save to SSD before reclaim; idle release now frees prefill/decode buffers (dropping idle Metal footprint from ~1.8 GiB to ~247 MiB); cached MLX n-gram rows persist across restarts on ≥48 GB Macs.
- **Energy Mode, LoRA, `oQh v2` & `--strict-thinking auto` (`1.8.1`–`1.8.2`):** Optional `--gpu-share` (50–100%) for quieter fans, runtime PEFT `--lora DIR`, Qwen4 `oQh v2` support (`Jundot/Qwen4-35B-A3B-oQ3h-mtp`), up to 1,024 images/request, and `--strict-thinking on|auto|off`.

## Benchmark Results (Apple M4 Max 128 GB)

### Splash 1.9.0 Full Matrix (`bench/bench_qwen4.py`, 20 Dec 2026 — Inco DFlash2 + Resident PLE)

Measured on **Apple M4 Max (40 GPU cores, 128 GB unified memory, macOS 27.0.1, Battery Power / Automatic mode)** with **Splash `1.9.0`**, `incoai/Qwen4-35B-A3B-DFlash2`, `--ple-memory off` (full 10.7 GiB PLE table resident in RAM), `--expert-memory off`, `--kv-format int8`, `--state-format fp32`, `--activations bf16`, `--max-memory 88G`, `1,048,576` context, Qwen4 model-card sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `reasoning_effort=low`, 512 output tokens/stream, unique nonces; raw numbers in [`results/bench-mac-splash-dflash2.json`](results/bench-mac-splash-dflash2.json)):

| Benchmark (`T=1.0, top_p=0.95, top_k=20`, 512 tok / cold prefill) | Splash `1.7.7` *(RadixArk, `ple=auto`, historical)* | **Splash `1.9.0`** *(Inco draft, `ple=off`, Battery)* | Delta |
|---|---:|---:|---:|
| **Decode Prose C1** | 105.9 tok/s | **138.1 tok/s** *(139.6 / 136.5, TTFT 38–76 ms)* | **+30.4%** |
| **Decode Code C1** | 160.9 tok/s | **167.1 tok/s** *(165.8 / 168.4, TTFT 69 ms)* | **+3.9%** |
| **Decode Prose C4 (agg / per-stream)** | 227.4 / 60.2 tok/s | **259.3 / 71.0 tok/s** *(8.07 s wall)* | **+14.0% / +17.9%** |
| **Decode Code C4 (agg / per-stream)** | 268.1 / 76.9 tok/s | **281.6 / 80.3 tok/s** *(7.50 s wall)* | **+5.0% / +4.4%** |
| **Cold Prefill 8K (`cached=0`)** | 1,497.8 tok/s *(5.36 s)* | **1,641.9 tok/s** *(4.92 s)* | **+9.6%** |
| **Cold Prefill 16K (`cached=0`)** | 1,448.4 tok/s *(11.15 s)* | **1,539.6 tok/s** *(10.43 s)* | **+6.3%** |
| **Cold Prefill 32K (`cached=0`)** | 1,202.5 tok/s *(26.88 s)* | **1,448.2 tok/s** *(22.13 s)* | **+20.4%** |
| **1-lane step cost (`8:8` / `16:16`)** | 17.68 / 22.64 ms *(1.8.0)* | **16.04 / 20.77 ms** | **-9.3% / -8.3%** |

<details>
<summary>Previous Splash 1.8.0 AC High Power Mode Short Sweep &amp; Apple9 Tuning Notes (12 Dec 2026)</summary>

Measured on AC **High Power Mode** with Splash `1.8.0` (`results/bench-mac-splash-1.8.0-short.json`):
- **Greedy `T=0.0` (256t)**: Prose **174.4 tok/s** (`3.2 tok/cyc`), Code **207.9 tok/s** (`4.0 tok/cyc`)
- **Sampled `T=1.0` (256t)**: Prose **119.4 tok/s** (`2.4 tok/cyc`), Code **140.6 tok/s** (`2.6 tok/cyc`)
- **Cold Prefill (AC High Power)**: 4K **1,941.3 tok/s** (`2.10 s`), 8K **1,827.1 tok/s** (`4.40 s`)

![Historical Qwen4-35B-A3B on Apple M4 Max benchmark](docs/img/qwen4-mac-speed.jpg)

</details>

> **Apple M4 Max (Apple9) tuning notes:**
> - **`--ple-memory off` on 96–128 GB Macs:** MLX checkpoints store PLE codes, scales, and biases in separate planes, so streamed PLE (`--ple-memory auto`) incurs up to 3 uncached SSD reads per missing n-gram row. Pinning all 10.7 GiB in RAM removes SSD stalls completely inside `--max-memory 88G` (~40 GiB guaranteed free for macOS/apps).
> - **Keep `--kv-format int8` + `--state-format fp32` on M4 (Apple9):** Tested `--kv-format nvfp4` and `--state-format bf16` on M4 Max — both lowered speculative acceptance (`4.0 → 3.3–3.4` tok/cycle) because Apple9 lacks hardware FP4 instructions. Reserve `--kv-format nvfp4` for memory-constrained Macs (24–48 GB) where 1.7× KV capacity matters more.
> - **`--activations bf16`:** Splash automatically keeps Apple9 on bf16 activations (int8 matmul is M5/Apple10+ only).

## Requirements & Memory Sizing

- **Hardware:** Apple Silicon **M3 or newer** (Metal GPU family 9+: M3 / M4 / M5 / M6) + **macOS 26.4+**. *(M1/M2 users: use the [`m1-m2` branch](https://github.com/BedsideTokens/Qwen4-35B-A3B-Mac-Splash/tree/m1-m2).)*
- **Unified Memory:**
  - **96–128 GB** *(tested on 128 GB M4 Max)*: `unsloth/Qwen4-35B-A3B-MLX-4bit` (~33 GiB incl. vision tower) + `incoai/Qwen4-35B-A3B-DFlash2` (0.79 GiB). `start-splash.sh` automatically sets `--ple-memory off --expert-memory off --max-memory 88G`, pinning 100% of weights, routed experts, and the full PLE n-gram table in RAM while reserving ~40 GiB for macOS and desktop apps.
  - **32–64 GB** *(supported by Splash, not directly tested by us)*: runs this same MLX 4-bit + DFlash2 recipe out of the box — `start-splash.sh` keeps `--ple-memory auto --expert-memory auto`, streaming the ~10.7 GiB PLE table (and cold experts on 32 GB) from SSD. On 48–64 GB Macs you can also try `--ple-file-cache on` or `--kv-format nvfp4` for 1.7× KV capacity.
  - **16–24 GB** *(supported by Splash, not directly tested by us)*: runs via automatic SSD PLE/expert streaming (`splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` / `:UD-IQ2_M` / `Jundot/Qwen4-35B-A3B-oQ3h-mtp` + `--kv-format nvfp4`).

> **What was tested vs. untested:** Full C1/C4 sampled decode (512t) & 8K/16K/32K cold prefill matrices were measured on a **MacBook Pro M4 Max (128 GB, macOS 27.0.1)** using `unsloth/Qwen4-35B-A3B-MLX-4bit` (text + vision) + `incoai/Qwen4-35B-A3B-DFlash2` on **Splash 1.9.0** (`--ple-memory off --expert-memory off --kv-format int8 --state-format fp32 --max-memory 88G --strict-thinking on`). **16–64 GB Macs**, **`oQh v2`**, **LoRA adapters**, **high concurrency (`> 4`)**, **`mlx-community` MLX variants**, and **GGUF variants** are documented from Splash's release notes and have **not** been directly benchmarked by us.

## Setup

### 1. Install or upgrade Splash (`>= 1.9.0`)

```bash
brew update && brew upgrade splash
splash --version   # Splash 1.9.0+
```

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
- `QWEN4_REASONING=high`
- `QWEN4_STRICT_THINKING=on` (`on` | `auto` | `off`; `1`/`0` also accepted)
- `QWEN4_PLE_MEMORY` (auto-defaults to `off` on `>= 96 GB` Macs, `auto` below 96 GB)
- `QWEN4_EXPERT_MEMORY` (auto-defaults to `off` on `>= 96 GB` Macs, `auto` below 96 GB)
- `QWEN4_MAX_MEMORY` (auto-defaults to `88G` on `>= 96 GB` Macs, Splash `auto` below 96 GB)
- `QWEN4_KV_FORMAT=int8`, `QWEN4_STATE_FORMAT=fp32`, `QWEN4_IDLE_RELEASE=20m`
- `QWEN4_MAX_CONCURRENT` (optional, up to `64` in Splash `1.9.0`; default `4`)
- `QWEN4_DECODE_GAP` (optional prompt step target in ms; default `500`)
- `QWEN4_GPU_SHARE` (optional Energy Mode `50`–`100` for quieter fans; default `100`)
- `QWEN4_LORA` (optional local PEFT LoRA adapter directory)
- `QWEN4_EXTRA_ARGS` (optional extra `splash serve` flags)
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

- **Engine & fine-tuned DFlash2 drafter:** [Inco AI — Splash](https://github.com/incoai/splash) (`1.9.0`, Apache-2.0) & [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) (Apache-2.0)
- **Base model:** [Qwen Team — `Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0)
- **MLX 4-bit conversion:** [Unsloth — `unsloth/Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit)
- **Original DFlash2 drafter:** [RadixArk — `RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **CLI agent:** [Mario Zechner — `pi-mono`](https://github.com/badlogic/pi-mono)
