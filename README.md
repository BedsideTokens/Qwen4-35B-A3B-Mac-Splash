# Qwen4-35B-A3B on Apple Silicon (Splash 1.7.7 + RadixArk DFlash2 + Looped-Qwen4)

Local recipe for **Qwen4-35B-A3B** (`unsloth/Qwen4-35B-A3B-MLX-4bit`, 33 GiB) paired with **RadixArk's DFlash2** parallel block drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`, 0.79 GiB) and Jason Titus's **Looped-Qwen4-35B-A3B** open-channel pure-recurrence adapter ([`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B), ~24 MB, MIT) on **Splash 1.7.7** for Apple Silicon (tested on MacBook Pro M4 Max, 128 GB unified memory, macOS 27.0.1), wired into [`pi`](https://github.com/badlogic/pi-mono).

![Qwen4-35B-A3B on Apple M4 Max benchmark](docs/img/qwen4-mac-speed.jpg)

## What's New: Looped Reasoning (`T=3` / `T=2`) on Splash 1.7.7

Splash `1.7.7` (`#979`) adds native `--loop-adapter` support for `sliderforthewin/Looped-Qwen4-35B-A3B` alongside multi-turn reply-state caching (`#988`) and faster Qwen4 decode (`#962`):

- **Zero base-weight changes:** Runs middle layers `L12..27` for `T=2` (56 layer applications) or `T=3` (72 layer applications) per token using a ~24 MB adapter (`0` layer LoRAs, 100% untouched base weights).
- **Works natively with RadixArk DFlash2:** Splash maps DFlash2's tap layers (`19, 23, 27, 31, 35`) onto the final loop pass automatically, preserving `2.0–3.2 tok/cycle` acceptance.
- **Isolated prefix caches:** Adapter files are part of the model identity, so base `T=1`, `T=2`, and `T=3` prefix caches never collide.
- **One-env-var switching:** `./start-splash.sh` defaults to `QWEN4_LOOP=t3` (`mlx/default_t3`) and switches cleanly between `t3`, `t2`, and `off` (`T=1`).
- **Upstream reasoning lift** *(reported by [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) on paired FP8 H100 suites at `T=3`)*: `+18.33 pp` LiveCodeBench v6 (`48.33% → 66.67%`), `+12.12 pp` LCB Hard (`18.18% → 30.30%`), `+6.67 pp` AIME 2024 (`86.67% → 93.33%`), `+3.33 pp` AIME 2025, and `+3.33 pp` BFCL Tool Calling (`90.00% → 93.33%`).

> **Note:** Always point `--loop-adapter` at **`mlx/default_t3`** or **`mlx/default_t2`**. Splash 1.7.7 explicitly rejects the `sushi/` and `loop/` folders (`sushi_compat: true`) and `loop_cd_omega != 0`.

## Benchmark Results (Apple M4 Max 128 GB)

Measured on MacBook Pro M4 Max 128 GB (`--kv-format int8`, `--activations bf16`, 1,048,576 context) with Qwen4 model-card sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`), `reasoning_effort=low`, 512 output tokens per stream (`bench/bench_qwen4.py`):

### Decode (`512` tokens, unique nonces) — Base `T=1` vs. Looped `T=2` vs. Looped `T=3`

| Mode (MLX 4-bit + DFlash2) | Prose C1 | Code C1 | Prose C4 (agg / stream) | Code C4 (agg / stream) | DFlash2 acceptance | Raw JSON |
|---|---:|---:|---:|---:|---:|---|
| **Base `T=1`** *(Splash 1.7.6, `QWEN4_LOOP=off`)* | **116.4 tok/s** | **129.9 tok/s** | **236.5** (62.6) | **265.3** (80.8) | 2.1–3.3 tok/cycle | [`bench-mac-splash-dflash2.json`](results/bench-mac-splash-dflash2.json) |
| **Looped `T=2`** *(Splash 1.7.7, `mlx/default_t2`)* | **78.3 tok/s** | **100.8 tok/s** | **165.7** (42.2) | **199.5** (53.9) | 2.0–3.2 tok/cycle | [`bench-mac-splash177-loop-t2-dflash2.json`](results/bench-mac-splash177-loop-t2-dflash2.json) |
| **Looped `T=3`** *(Splash 1.7.7, `mlx/default_t3`, default)* | **72.3 tok/s** | **76.9 tok/s** | **139.7** (36.2) | **166.1** (44.7) | 2.0–3.0 tok/cycle | [`bench-mac-splash177-loop-t3-dflash2.json`](results/bench-mac-splash177-loop-t3-dflash2.json) |

### Cold Prefill (`cached_tokens = 0`)

| Mode | 8K Prompt | 16K Prompt | 32K Prompt |
|---|---:|---:|---:|
| **Base `T=1`** *(Splash 1.7.6)* | **1,575 tok/s** (5.14 s) | **1,416 tok/s** (11.39 s) | **1,311 tok/s** (24.63 s) |
| **Looped `T=2`** *(Splash 1.7.7)* | **1,029 tok/s** (7.86 s) | **989 tok/s** (16.31 s) | **948 tok/s** (34.01 s) |
| **Looped `T=3`** *(Splash 1.7.7)* | **771 tok/s** (10.47 s) | **766 tok/s** (21.16 s) | **772 tok/s** (41.83 s) |

> Each loop pass keeps its own KV and Gated DeltaNet state (`~1.4×` per-token KV/state at `T=2`, `~1.8×` at `T=3`).

## For AI Coding Agents

Point your agent (`pi`, Claude Code, Codex, Antigravity, etc.) at this repository and tell it to follow [`AGENTS.md`](AGENTS.md) — it includes automated pre-flight checks (Apple Silicon, macOS 26+, RAM-based quant selection), safe non-destructive Splash 1.7.7 setup, Looped-Qwen4 adapter download, `pi` wiring with backups, and live verification.

## Requirements

- **Apple Silicon Mac** (M-series, `arm64`) running **macOS 26 or newer** (required by Splash 1.7.7).
- **24 GB+ unified memory** supported by Splash 1.7.7:
  - **64–128 GB** (**tested on MacBook Pro M4 Max 128 GB**): `unsloth/Qwen4-35B-A3B-MLX-4bit` (33 GiB on disk: ~21 GiB active weights + ~12 GiB PLE n-gram table) + DFlash2 (0.79 GiB) + Looped adapter (~24 MB on disk / ~48 MB in RAM) stay 100% resident in RAM with large KV/prefix cache headroom even at `T=3`.
  - **32–48 GB** *(supported by Splash 1.7.7, not directly tested by us)*: runs this same MLX 4-bit + DFlash2 recipe out of the box — active weights are ~21 GiB and Splash automatically streams the ~12 GiB PLE n-gram table (and cold experts if needed) from SSD via `--ple-memory` / `--expert-memory`. Consider `QWEN4_LOOP=t2` or `QWEN4_LOOP=off` if you need extra long-context KV headroom.
  - **24 GB** *(supported by Splash 1.7.7, not directly tested by us)*: runs via automatic SSD PLE/expert streaming (Splash upstream verified 36 GB `UD-Q4_K_M` at 46 tok/s on a 24 GB Mac mini, or use `:UD-IQ2_M` for extra KV headroom; `QWEN4_LOOP=off` recommended on 24 GB).

> **What was tested vs. untested:** All numbers and `pi` checks in this repo were measured on a **MacBook Pro M4 Max (128 GB, macOS 27.0.1)** using `unsloth/Qwen4-35B-A3B-MLX-4bit` (text-only) + `RadixArk/Qwen4-35B-A3B-Dflash2` (+ `sliderforthewin/Looped-Qwen4-35B-A3B` `mlx/default_t2` and `mlx/default_t3` on Splash 1.7.7). **24–48 GB Macs**, **MLX vision variants** (`mlx-community/Qwen4-35B-A3B-4bit`/`6bit`), and **GGUF variants** are documented from Splash's release notes and have **not** been directly benchmarked by us.

## Setup

### 1. Install or upgrade Splash (>= 1.7.7)

```bash
brew update && brew upgrade splash
splash --version   # 1.7.7+ (required for --loop-adapter)
```

### 2. Download weights, DFlash2 drafter & Looped adapter

```bash
hf download unsloth/Qwen4-35B-A3B-MLX-4bit --local-dir ~/.omlx/models/Qwen4-35B-A3B-MLX-4bit
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2
hf download sliderforthewin/Looped-Qwen4-35B-A3B \
  --include "mlx/default_t2/*" "mlx/default_t3/*" \
  --local-dir ~/models/Looped-Qwen4-35B-A3B
```

> Note: `unsloth/Qwen4-35B-A3B-MLX-4bit` is text-only (omits the vision tower). For vision + MLX on Splash 1.7.7, use `mlx-community/Qwen4-35B-A3B-4bit` or `6bit`, or `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` with `mmproj`.

### 3. Start the server

```bash
./start-splash.sh start                    # default: Looped T=3 + DFlash2 on http://127.0.0.1:8012/v1
QWEN4_LOOP=t2 ./start-splash.sh restart    # faster Looped T=2 + DFlash2
QWEN4_LOOP=off ./start-splash.sh restart   # Base T=1 + DFlash2 (fastest decode)
./start-splash.sh status
./start-splash.sh stop
```

Environment overrides: `QWEN4_LOOP=t3|t2|off`, `QWEN4_LOOP_ADAPTER=/custom/path`, `QWEN4_PORT=8012`, `QWEN4_REASONING=high`, `QWEN4_IDLE_RELEASE=10m`.

### 4. Configure `pi`

Merge [`pi/models-snippet.json`](pi/models-snippet.json) into `~/.pi/agent/models.json` under `"providers"`, and set `"defaultProvider": "qwen4"`, `"defaultModel": "Qwen4-35B-A3B-MLX-DFlash2"` in `~/.pi/agent/settings.json`.

Qwen4 supports `low`, `high`, and `xhigh` reasoning efforts (plus `none`/`off`), mapped cleanly via `thinkingLevelMap` in `pi/models-snippet.json`.

### 5. Reproduce the benchmark

```bash
python3 bench/bench_qwen4.py
```

## Credits & Licenses

See [`CREDITS.md`](CREDITS.md) for full details:

- Model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0)
- MLX 4-bit conversion: [unsloth/Qwen4-35B-A3B-MLX-4bit](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit)
- DFlash2 drafter: [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- Looped adapter: [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (MIT, Jason Titus — [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen) & [`jasontitus/loopedqwen-next`](https://github.com/jasontitus/loopedqwen-next))
- Engine: [incoai/splash](https://github.com/incoai/splash) (Apache-2.0, Splash 1.7.7)
