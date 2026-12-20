# Qwen4-35B-A3B on Apple M1 / M2 Macs (`nanoattention` `v0.3.90` + DFlash2 & `oMLX` `0.8.7` + DFlash2 / Lightning MTP · ≥ 24 GB)

Hardware-verified local recipes for running **Qwen4-35B-A3B** on **Apple M1 and M2 Macs (24 GB–192 GB unified memory)**, tested directly on an **Apple M1 Max (32-core GPU, 64 GB unified memory, macOS 27.2.1)**.

> **Agent & User Branch Selection by Chip:**
> - **Apple M3 / M4 / M5 / M6** on **macOS 26.4+** → use the **[`main` branch](https://github.com/BedsideTokens/Qwen4-35B-A3B-Mac-Splash/tree/main)** (**Splash 1.9.0 + Inco DFlash2**, tested & verified on M4 Max 128 GB).
> - **Apple M1 / M2** (any variant, ≥ 24 GB) or **macOS 15 Sequoia – 26.3** → stay on **`m1-m2`** *(this branch; Splash does not support M1/M2)*.

---

## Choose Your Engine by Unified Memory

| Mac Unified Memory (M1 / M2) | Recommended Engine | Checkpoint & Drafter | Why This Path | Hardware Status |
|---|---|---|---|---|
| **64–192 GB** *(M1/M2 Max 64 GB, M1/M2 Ultra)* | **[Path A: `nanoattention` `v0.3.90` + M1 Max Prefill Patch](#path-a-nanoattention-v0390--dflash2-64-gb-fastest)** | [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit) (`30 GiB`, uniform `Q4_g64`) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`754 MiB`) | Fastest M1/M2 stack: **695–757 tok/s** cold 4K prefill, **658 tok/s** cold 12.3K prefill, **27K–36K tok/s** warm `.nkv`/`.df2` cache reload, **121.4 tok/s** code decode, pure **FP32** KV/GDN (`mean_KL = 0.0160`) | **Verified on M1 Max 64 GB** *(benchmarked on `v0.3.86`; patch verified conflict-free on `v0.3.90`)* |
| **24–48 GB** *(or zero-compile DMG / vision input on 64 GB+)* | **[Path B: `oMLX 0.8.7+` + DFlash2 / Lightning MTP](#path-b-omlx-087--dflash2--lightning-mtp-2448-gb--zero-build)** | [`Jundot/Qwen4-35B-A3B-oQ3h-mtp`](https://huggingface.co/Jundot/Qwen4-35B-A3B-oQ3h-mtp) (`16.94 GiB` RAM w/ SSD PLE offload on 24 GB) or [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) (`20.9 GiB` on 32–48 GB) | **SSD N-gram PLE Offload** fits Qwen4 on 24–48 GB Macs cleanly; `oMLX 0.8.7` adds **DFlash2**, **`oQh v2` trellis** (-43% KL on 24 GB), +9–13% M2 Max PLE offload decode, native DMG install, and full vision input | **Verified on M1 Max 64 GB** *(benchmarked on `0.8.5`; `0.8.7` DFlash2 & `oQh v2` schema verified against upstream)* |

### What's New in Upstream `nanoattention v0.3.90` & `oMLX 0.8.7`

- **`nanoattention` `v0.3.86 → v0.3.90`:** Added default-checked **Firelang NEON ARM64** CPU sampling and speculative kernels (`fire_greedy_f32`, `fire_propose`, `fire_accept`, `fire_next_ge_f32`, `fire_filter_ge_f32`; enabled by default in release builds, `NANO_USE_FIRE=0` falls back to pure Zig; standard `zig build -Doptimize=ReleaseFast` has zero Firelang build dependency). None of the 6 Metal/Zig files touched by [`patches/m1max-32core-prefill.patch`](patches/m1max-32core-prefill.patch) changed between `v0.3.86` and `v0.3.90`, and the patch passes `git apply --check` cleanly on `v0.3.90`.
- **`oMLX` `0.8.5 → 0.8.7`:**
  - **DFlash2 for Qwen4-35B-A3B:** Pair `oQ*-mtp` checkpoints with `RadixArk/Qwen4-35B-A3B-Dflash2` (loaded in 4-bit by default to save RAM; mutually exclusive with `mtp_enabled`). Upstream reports up to **+30% to +44%** faster Qwen4 decode vs `0.8.5` Lightning MTP.
  - **`oQh v2` trellis quantization:** [`Jundot/Qwen4-35B-A3B-oQ3h-mtp`](https://huggingface.co/Jundot/Qwen4-35B-A3B-oQ3h-mtp) (`28.84 GiB` disk / **`16.94 GiB`** RAM without n-gram PLE) cuts KL against BF16 by **-38% to -43%** vs `oQ3e-mtp` (`0.092` vs `0.162` FLORES, `0.050` vs `0.080` Code), approaching `oQ4e-mtp` (`0.073` / `0.034`) while saving **4 GiB** — ideal for **24 GB M1/M2 Macs**.
  - **Faster M1/M2 PLE offload & multi-request decode:** Upstream reports **+9% to +13%** faster Qwen4 PLE SSD offload decode on M2 Max (`100.0 → 108.9 tok/s`, and `70.4 → 79.3 tok/s` at 64K), **+15%** faster 2-request 16K decode on M2 Max (`85.0 → 97.7 tok/s`), and shared prompt prefix across concurrent arriving requests.

---

## Verified Benchmarks (Apple M1 Max, 32-Core GPU, 64 GB Unified Memory)

All measurements below were run on the same physical **Apple M1 Max (32-core GPU, 64 GB, AC power, `thermalState == 0` nominal)** on `nanoattention v0.3.86` and `oMLX 0.8.5` (not yet re-benchmarked on `v0.3.90` / `0.8.7`). Raw sanitized logs are in [`results/bench-m1max-nanoattention.json`](results/bench-m1max-nanoattention.json) and [`results/bench-m1max-omlx.json`](results/bench-m1max-omlx.json).

### Live HTTP Comparison (`oMLX 0.8.5` vs. Patched `nanoattention v0.3.86` + DFlash2)

| Metric | `oMLX 0.8.5` (`oQ4e-mtp` + Lightning MTP) | `nanoattention v0.3.86` + M1 Max Patch + DFlash2 | Delta |
|---|---:|---:|---:|
| **Cold 4K Prefill** | `610.7 tok/s` (`6.59 s`, `4,023` tok) | **`695.4 tok/s`** HTTP (`5.84 s`, `4,060` tok) / **`701.0 tok/s`** real-code CLI | **`+13.9%` to `+14.8%`** |
| **Cold 8K / 12K Prefill** | `562.7 tok/s` @ 8K (`14.64 s`) · `487.3 tok/s` @ 16K (`33.94 s`) | **`658.1 tok/s` @ 12.3K** HTTP (`18.74 s`, `12,331` tok) · `697.2 tok/s` stock LCG @ 8K | **`+17%` vs 8K / `+35%` vs 16K** |
| **Warm 4K Multi-Turn (GPU Prefix Hit)** | — | **`35,948 tok/s` effective** (`114 ms` prefill, `4,067` reused tok, `154 ms` wall) | Instant multi-turn |
| **Warm 4K Cartridge Reload (Disk `.nkv`/`.df2`)** | — | **`27,402 tok/s` effective** (`150 ms` prefill, `4,094` reused tok, `232 ms` wall) | Persists across sessions |
| **Decode — Code (`T=1.0, top_p=0.95, top_k=20, low`)** | `72.2 tok/s` (`73.0 / 71.3`, 256 tok) | **`121.4 tok/s`** (128 tok, `98` acc / `30` DFlash2 batches = `4.27` tok/step) | **`+68%`** |
| **Decode — Prose (`T=1.0, top_p=0.95, top_k=20, low`)** | `77.0 tok/s` (`77.8 / 76.1`, 256 tok) | **`82.5 tok/s`** (128 tok, `73` acc / `55` DFlash2 batches) | **`+7.2%`** |
| **KV / GDN Precision** | MLX KV | **Pure FP32** (`kv_storage: "fp32"`, `mean_KL = 0.0160`) | Bit-exact parity |

### Included 4-Kernel M1 Max Prefill Patch ([`patches/m1max-32core-prefill.patch`](patches/m1max-32core-prefill.patch))

Built on `justrach/nanoattention` `v0.3.86` (`956bd7b`) and verified conflict-free on **`v0.3.90`** (`git apply --check`), our optional patch ships 4 Metal prefill optimizations that each achieved **`0.00e+00` max-abs error** in standalone ABBA labs and **`130/130` bit-exact real-35B greedy token parity** (`65/65` @ 4K `cksum=436275`, `65/65` @ 8K `cksum=545146`):

| Optimization | Runtime Toggle (default `1`) | Isolated ABBA Lab Gain | 8K GPU Profile Share (Stock → Opt) |
|---|---|---:|---:|
| **GDN Prefill `G7c`** (`64dv`, `cnt=24`, direct global `o` write) | `NANO_PREFILL_GDN_OPT` | **`+18.9%`** | `5.8% → 4.8%` (`-1.0 pp`) |
| **Sparse QSA Prefill** (register-filled K/V, hoisted `Q^T`, 2 barriers/32 keys) | `NANO_PREFILL_QSA_REGFILL` | **`+10.5%`** | `6.8% → 6.2%` (`-0.6 pp`) |
| **Dense & Multi-Proj `2s` 8×8 Super-Tile Swizzle** (`_swz8x8`) | `NANO_PREFILL_SWZ` | **`+1.5%–1.6%`** (`7.46 TFLOP/s` on `in_proj`) | Covers ~38% of prefill GPU time |
| **Small-M Dense Q4 `2s` Routing** (`m == 512`, `m >= 260 & K >= 4096`) | `NANO_PREFILL_SMALL_2S` | **`+11.0%`** @ `m=512` | Eliminates `5.6%` `4s` bucket (`n=316`) |

---

## Path A: `nanoattention` `v0.3.90` + DFlash2 (64 GB+, Fastest)

> **Checkpoint compatibility rule:** `nanoattention` requires the uniform `Q4_g64` checkpoint **`mlx-community/Qwen4-35B-A3B-4bit`** (~30 GiB). Mixed-precision `oQ4e-mtp` (contains 6-bit tensors) and `unsloth/Qwen4-35B-A3B-MLX-4bit` (contains 5-bit tensors) are **not** supported by `nanoattention`.

### 1. Clone, Apply the M1 Max Prefill Patch, and Build (`Zig` + `Metal`)

Requires Xcode Command Line Tools (`xcrun metal`) and Zig `0.17.0+` (matching `nanoattention`'s `build.zig.zon`).

```bash
git clone https://github.com/justrach/nanoattention.git "$HOME/src/nanoattention"
cd "$HOME/src/nanoattention"
git checkout v0.3.90

# Optional (recommended on M1 Max 32-core): apply the 4-kernel 0.00e+00-parity prefill patch
git apply /path/to/this-repo/patches/m1max-32core-prefill.patch

zig build -Doptimize=ReleaseFast
```

### 2. Create a Python 3.12+ Venv for `qwen4_adapter.py`

> **Why a venv?** macOS system Python 3.9 with `transformers 4.x` raises `ValueError: Tokenizer class TokenizersBackend does not exist` on Qwen4's tokenizer config. Use Python 3.12–3.14 with `transformers >= 5.x`:

```bash
python3.14 -m venv "$HOME/src/nanoattention/.venv"   # or python3.12 / python3.13
"$HOME/src/nanoattention/.venv/bin/pip" install --upgrade pip
"$HOME/src/nanoattention/.venv/bin/pip" install "transformers>=5.0" tokenizers jinja2 numpy
```

### 3. Download Uniform `Q4_g64` Weights + DFlash2 Drafter

```bash
mkdir -p "$HOME/models"
HF_HUB_DISABLE_XET=1 hf download mlx-community/Qwen4-35B-A3B-4bit \
  --local-dir "$HOME/models/qwen4-35b-a3b-4bit" --max-workers 8
HF_HUB_DISABLE_XET=1 hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir "$HOME/models/qwen4-35b-a3b-dflash2" --max-workers 8
```

### 4. Start & Smoke-Test the Server (`:8088`)

```bash
./start-nanoattention.sh start    # serves http://127.0.0.1:8088/v1 (Bearer key: local)
./start-nanoattention.sh status
./start-nanoattention.sh test
./start-nanoattention.sh stop
```

Key defaults in [`start-nanoattention.sh`](start-nanoattention.sh) (all overrideable via environment variables):
- `QWEN4_NANO_HOST=127.0.0.1`, `QWEN4_NANO_PORT=8088`, `NANOATTENTION_API_KEY=local`
- `QWEN4_CONTEXT=262144`, `QWEN4_MAX_TOKENS=32768`, `QWEN4_REASONING=low`
- `QWEN4_CACHE_DIR=$HOME/.cache/nanoattention-kv`, `QWEN4_CACHE_MAX_GB=12` (async `.nkv`/`.df2` cartridge cache)
- `NANO_ALIGN_MOE=0`, `NANO_DFLASH_VERIFY_MAX=8`, and `NANO_PREFILL_{GDN_OPT,QSA_REGFILL,SWZ,SMALL_2S}=1` (set any to `0` to revert that individual kernel to stock; `NANO_USE_FIRE=0` forces pure-Zig CPU sampling on Firelang release builds)

### 5. Wire into `pi`

Merge [`pi/models-snippet-nanoattention.json`](pi/models-snippet-nanoattention.json) into `~/.pi/agent/models.json` under `"providers"`.

---

## Path B: `oMLX 0.8.7+` + DFlash2 / Lightning MTP (24–48 GB & Zero-Build)

Use `oMLX` if your M1/M2 Mac has **24–48 GB unified memory** (where SSD N-gram PLE offload is required), or if you want a **zero-compile DMG** install with **vision input** on 64 GB+.

### Choose Your `oQ*-mtp` Checkpoint by Unified Memory

| Mac Unified Memory (M1 / M2) | Recommended Checkpoint | Disk Size | RAM with SSD PLE Offload | RAM with PLE in Memory | Recommended Setting |
|---|---|---:|---:|---:|---|
| **24 GB** *(e.g. M2 24 GB)* | [`Jundot/Qwen4-35B-A3B-oQ3h-mtp`](https://huggingface.co/Jundot/Qwen4-35B-A3B-oQ3h-mtp) *(or [`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp))* | 28.84 GiB | **16.9 GiB** | 28.8 GiB *(won't fit)* | **SSD PLE Offload ON** (`--memory-guard balanced`; `oQ3h` cuts KL by -43% vs `oQ3e`) |
| **32–48 GB** *(e.g. M1/M2 Max 32 GB)* | [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) *(or [`Jundot/Qwen4-35B-A3B-oQ4h-mtp`](https://huggingface.co/Jundot/Qwen4-35B-A3B-oQ4h-mtp))* | 32.80 GiB | **20.9 GiB** | 32.8 GiB *(won't fit)* | **SSD PLE Offload ON** |
| **64 GB** *(verified on M1 Max 64 GB)* | [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) *(or `Jundot/Qwen4-35B-A3B-oQ4h-mtp`)* | 32.80 GiB | 20.9 GiB | **32.8 GiB** | **PLE in RAM** (or SSD offload ON for huge KV headroom) |
| **96–192 GB** *(M1/M2 Ultra)* | [`mlx-community/Qwen4-35B-A3B-oQ6e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ6e-mtp) *(or [`Jundot/Qwen4-35B-A3B-oQ6h-mtp`](https://huggingface.co/Jundot/Qwen4-35B-A3B-oQ6h-mtp))* | 45.38 GiB | 28.7 GiB | **45.4 GiB** | **PLE in RAM** |

### 1. Install `oMLX >= 0.8.7`

Install the signed DMG from [github.com/jundot/omlx/releases/tag/v0.8.7](https://github.com/jundot/omlx/releases/tag/v0.8.7) (available for both **macOS 26/27** and **macOS 15 Sequoia**; includes native custom Metal kernels with no Xcode required), or via Homebrew if full Xcode is installed:

```bash
brew tap jundot/omlx https://github.com/jundot/omlx
brew install jundot/omlx/omlx --with-custom-kernel
```

*(Note: if installing via `pip`, run `pip install -U pip` first if on pip 24.1–25.3.)*

### 2. Download an `oQ*-mtp` Checkpoint

```bash
mkdir -p "$HOME/.omlx/models"
hf download mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
  --local-dir "$HOME/.omlx/models/Qwen4-35B-A3B-oQ4e-mtp"
# On 24 GB Macs (higher quality oQh v2 trellis):
# hf download Jundot/Qwen4-35B-A3B-oQ3h-mtp --local-dir "$HOME/.omlx/models/Qwen4-35B-A3B-oQ3h-mtp"
```

### 3. Configure `~/.omlx/model_settings.json`

```bash
# Default: bundled 2B Lightning MTP (no extra draft download required)
python3 configure-omlx.py --model-id Qwen4-35B-A3B-oQ4e-mtp

# Faster (oMLX 0.8.7+): DFlash2 with RadixArk/Qwen4-35B-A3B-Dflash2 (4-bit quantized draft by default; automatically disables MTP)
python3 configure-omlx.py --model-id Qwen4-35B-A3B-oQ4e-mtp \
  --drafter dflash --dflash-draft RadixArk/Qwen4-35B-A3B-Dflash2
```

`configure-omlx.py` automatically backs up `~/.omlx/model_settings.json`, enforces `oMLX 0.8.7`'s mutual exclusivity between `dflash_enabled` and `mtp_enabled`/`vlm_mtp_enabled`, and sets `trust_remote_code`, `qwen4_ple_ssd_offload` (`< 60 GB`, or `< 90 GB` for `oQ6*`/`oQ8*`), `activation_fp16_enabled` (M1/M2), `a8_prefill_min_tokens: 128`, and official sampling (`T=1.0, top_p=0.95, top_k=20`). Pass `--dflash-bf16` to keep the DFlash draft in BF16 instead of 4-bit.

### 4. Start the Server & Wire into `pi`

```bash
./start-omlx.sh start    # serves http://127.0.0.1:8014/v1
./start-omlx.sh status
./start-omlx.sh stop
```

Merge [`pi/models-snippet.json`](pi/models-snippet.json) into `~/.pi/agent/models.json` under `"providers"`.

---

## Thermal & Benchmarking Tips on M1/M2 MacBook Pros

- Sustained long-context prefill loops on M1/M2 laptops can push macOS GPU `NSProcessInfo.processInfo.thermalState` from `0` (nominal) to `2` (serious) even while `pmset -g therm` reports no CPU warnings; display sleep (`UserIsActive=0`) can also reduce GPU clocks by 20–30%.
- Keep the Mac on AC power and let `thermalState` stay `0` when benchmarking. Run [`bench/bench_qwen4.py`](bench/bench_qwen4.py) for `oMLX` benchmarking.

## For AI Coding Agents

Point your agent (`pi`, Claude Code, Codex, Antigravity, etc.) at this branch (`m1-m2`) and tell it to follow [`AGENTS.md`](AGENTS.md) — it inspects chip, macOS version, and unified memory, automatically chooses **Path A (`nanoattention` + DFlash2)** on 64 GB+ or **Path B (`oMLX 0.8.7+` + SSD PLE offload)** on 24–48 GB, backs up configs before editing, and verifies live responses.

## Credits & Licenses

> **Standing on the shoulders of giants.** Zero model weights, drafters, or upstream inference engines are hosted here — see [`CREDITS.md`](CREDITS.md) for complete acknowledgements and upstream licenses.

- **`nanoattention` engine & `firelang`:** [Rach (`justrach`) — `justrach/nanoattention`](https://github.com/justrach/nanoattention) (`v0.3.90`)
- **DFlash2 drafter:** [RadixArk — `RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **`oMLX` engine & `oQh v2` trellis quantization:** [Jun Kim (`jundot`) & oMLX contributors — `jundot/omlx`](https://github.com/jundot/omlx) (`v0.8.7`, Apache-2.0) · [oQh HF Collection](https://huggingface.co/collections/Jundot/omlx-oqh-high-quality-trellis-quants)
- **Base model:** [Qwen Team — `Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0)
- **MLX checkpoints:** [`mlx-community`](https://huggingface.co/mlx-community) (`Qwen4-35B-A3B-4bit`, `oQ3e-mtp`, `oQ4e-mtp`, `oQ6e-mtp`, `oQ8e-mtp`) & [`Jundot`](https://huggingface.co/Jundot) (`oQ3h-mtp`, `oQ4h-mtp`, `oQ6h-mtp`)
- **Framework & CLI agent:** [Apple MLX](https://github.com/ml-explore/mlx) · [Mario Zechner — `pi-mono`](https://github.com/badlogic/pi-mono)
