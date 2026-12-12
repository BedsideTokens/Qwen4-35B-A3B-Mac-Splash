# Qwen4-35B-A3B on Apple M1 / M2 Macs (`nanoattention` + DFlash2 & `oMLX` + Lightning MTP · ≥ 24 GB)

Hardware-verified local recipes for running **Qwen4-35B-A3B** on **Apple M1 and M2 Macs (24 GB–192 GB unified memory)**, tested directly on an **Apple M1 Max (32-core GPU, 64 GB unified memory, macOS 27.2.1)**.

> **Agent & User Branch Selection by Chip:**
> - **Apple M3 / M4 / M5 / M6** on **macOS 26.4+** → use the **[`main` branch](https://github.com/BedsideTokens/Qwen4-35B-A3B-Mac-Splash/tree/main)** (**Splash 1.8.0 + RadixArk DFlash2**, tested & verified on M4 Max 128 GB).
> - **Apple M1 / M2** (any variant, ≥ 24 GB) or **macOS 15 Sequoia – 26.3** → stay on **`m1-m2`** *(this branch; Splash does not support M1/M2)*.

---

## Choose Your Engine by Unified Memory

| Mac Unified Memory (M1 / M2) | Recommended Engine | Checkpoint & Drafter | Why This Path | Hardware Status |
|---|---|---|---|---|
| **64–192 GB** *(M1/M2 Max 64 GB, M1/M2 Ultra)* | **[Path A: `nanoattention` `v0.3.86` + M1 Max Prefill Patch](#path-a-nanoattention--dflash2-64-gb-fastest)** | [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit) (`30 GiB`, uniform `Q4_g64`) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`754 MiB`) | Fastest M1/M2 stack: **695–757 tok/s** cold 4K prefill, **658 tok/s** cold 12.3K prefill, **27K–36K tok/s** warm `.nkv`/`.df2` cache reload, **121.4 tok/s** code decode, pure **FP32** KV/GDN (`mean_KL = 0.0160`) | **Verified on M1 Max 64 GB** |
| **24–48 GB** *(or zero-compile DMG / vision input on 64 GB+)* | **[Path B: `oMLX 0.8.5+` + Lightning MTP](#path-b-omlx-085--lightning-mtp-2448-gb--zero-build)** | [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) (`20.9 GiB` RAM w/ SSD PLE offload) or [`oQ3e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp) (`16.8 GiB` on 24 GB) | **SSD N-gram PLE Offload** fits Qwen4 on 24–48 GB Macs cleanly; native DMG install with no compiler required; full vision input | **Verified on M1 Max 64 GB** *(24–48 GB offload config verified against `oMLX 0.8.5`)* |

---

## Verified Benchmarks (Apple M1 Max, 32-Core GPU, 64 GB Unified Memory)

All measurements below were run on the same physical **Apple M1 Max (32-core GPU, 64 GB, AC power, `thermalState == 0` nominal)**. Raw sanitized logs are in [`results/bench-m1max-nanoattention.json`](results/bench-m1max-nanoattention.json) and [`results/bench-m1max-omlx.json`](results/bench-m1max-omlx.json).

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

Built on top of `justrach/nanoattention` `v0.3.86` (`956bd7b`), our optional patch ships 4 Metal prefill optimizations that each achieved **`0.00e+00` max-abs error** in standalone ABBA labs and **`130/130` bit-exact real-35B greedy token parity** (`65/65` @ 4K `cksum=436275`, `65/65` @ 8K `cksum=545146`):

| Optimization | Runtime Toggle (default `1`) | Isolated ABBA Lab Gain | 8K GPU Profile Share (Stock → Opt) |
|---|---|---:|---:|
| **GDN Prefill `G7c`** (`64dv`, `cnt=24`, direct global `o` write) | `NANO_PREFILL_GDN_OPT` | **`+18.9%`** | `5.8% → 4.8%` (`-1.0 pp`) |
| **Sparse QSA Prefill** (register-filled K/V, hoisted `Q^T`, 2 barriers/32 keys) | `NANO_PREFILL_QSA_REGFILL` | **`+10.5%`** | `6.8% → 6.2%` (`-0.6 pp`) |
| **Dense & Multi-Proj `2s` 8×8 Super-Tile Swizzle** (`_swz8x8`) | `NANO_PREFILL_SWZ` | **`+1.5%–1.6%`** (`7.46 TFLOP/s` on `in_proj`) | Covers ~38% of prefill GPU time |
| **Small-M Dense Q4 `2s` Routing** (`m == 512`, `m >= 260 & K >= 4096`) | `NANO_PREFILL_SMALL_2S` | **`+11.0%`** @ `m=512` | Eliminates `5.6%` `4s` bucket (`n=316`) |

In a thermal-gated (`thermalState == 0`) same-binary 4K real-code ablation, enabling all 4 toggles cut 4K prefill from **`6.105 s` (`670.9 tok/s`) → `5.843 s` (`701.0 tok/s`, `+4.5%`)** with identical greedy checksum (`ck=262`).

> **Why M1 Max cold prefill lands near `~700–760 tok/s`:** Microbenchmarking the 32-core M1 Max (`Apple7`) shows a true register-resident FP32 MMA ceiling of **`9.80 TFLOP/s`** (`float8x8 == half8x8` — Apple7 has no faster FP16 matrix pipe, so pure FP32 costs 0% peak throughput). Dense `Q4_g64` `in_proj` already runs at **`7.46 TFLOP/s` (76.1% of roof)** including 4-bit dequantization and DRAM traffic. Combined with recurrent GDN state scans and DRAM-bound FP32 Sparse QSA reads, `~700–760 tok/s` cold prefill is close to the pure-FP32 M1 Max ceiling — while `.nkv`/`.df2` cartridge caching delivers **`27K–36K tok/s`** effective warm prefill in multi-turn agent loops.

---

## Path A: `nanoattention` + DFlash2 (64 GB+, Fastest)

### Important Checkpoint Compatibility Rule
`nanoattention`'s Metal Q4 loader requires **uniform `bits ∈ {4, 8}` and `group_size ∈ {32, 64, 128}`**:
- **Use:** [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit) (`30 GiB`, uniform `Q4_g64`, 0 mixed-bit overrides) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`754 MiB`).
- **Do not use** `oQ4e-mtp` (6-bit tensor) or `unsloth/Qwen4-35B-A3B-MLX-4bit` (40 5-bit tensors) with `nanoattention` — they will reject at load time.

### 1. Clone, Apply the M1 Max Prefill Patch, and Build (`Zig` + `Metal`)

Requires Xcode Command Line Tools (`xcrun metal`) and Zig (`0.17.x` or the version pinned in `nanoattention`'s `build.zig.zon`).

```bash
git clone https://github.com/justrach/nanoattention.git "$HOME/src/nanoattention"
cd "$HOME/src/nanoattention"
git checkout v0.3.86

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
- `NANO_ALIGN_MOE=0`, `NANO_DFLASH_VERIFY_MAX=8`, and `NANO_PREFILL_{GDN_OPT,QSA_REGFILL,SWZ,SMALL_2S}=1` (set any to `0` to revert that individual kernel to stock)

### 5. Wire into `pi`

Merge [`pi/models-snippet-nanoattention.json`](pi/models-snippet-nanoattention.json) into `~/.pi/agent/models.json` under `"providers"`.

---

## Path B: `oMLX 0.8.5+` + Lightning MTP (24–48 GB & Zero-Build)

Use `oMLX` if your M1/M2 Mac has **24–48 GB unified memory** (where SSD N-gram PLE offload is required), or if you want a **zero-compile DMG** install with **vision input** on 64 GB+.

### Choose Your `oQ*-mtp` Checkpoint by Unified Memory

| Mac Unified Memory (M1 / M2) | Recommended Checkpoint | Disk Size | RAM with SSD PLE Offload | RAM with PLE in Memory | Recommended Setting |
|---|---|---:|---:|---:|---|
| **24 GB** *(e.g. M2 24 GB)* | [`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp) | 28.74 GiB | **16.8 GiB** | 28.7 GiB *(won't fit)* | **SSD PLE Offload ON** (`--memory-guard balanced`) |
| **32–48 GB** *(e.g. M1/M2 Max 32 GB)* | [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) | 32.80 GiB | **20.9 GiB** | 32.8 GiB *(won't fit)* | **SSD PLE Offload ON** |
| **64 GB** *(verified on M1 Max 64 GB)* | [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) | 32.80 GiB | 20.9 GiB | **32.8 GiB** | **PLE in RAM** (or SSD offload ON for huge KV headroom) |
| **96–192 GB** *(M1/M2 Ultra)* | [`mlx-community/Qwen4-35B-A3B-oQ6e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ6e-mtp) | 45.38 GiB | 28.7 GiB | **45.4 GiB** | **PLE in RAM** |

### 1. Install `oMLX >= 0.8.5`

Install the signed DMG from [github.com/jundot/omlx/releases](https://github.com/jundot/omlx/releases) (includes native custom Metal kernels with no Xcode required), or via Homebrew if full Xcode is installed:

```bash
brew tap jundot/omlx https://github.com/jundot/omlx
brew install jundot/omlx/omlx --with-custom-kernel
```

### 2. Download an `oQ*-mtp` Checkpoint

```bash
mkdir -p "$HOME/.omlx/models"
hf download mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
  --local-dir "$HOME/.omlx/models/Qwen4-35B-A3B-oQ4e-mtp"
# (Use mlx-community/Qwen4-35B-A3B-oQ3e-mtp on 24 GB Macs)
```

### 3. Configure `~/.omlx/model_settings.json`

```bash
python3 configure-omlx.py --model-id Qwen4-35B-A3B-oQ4e-mtp
```

Automatically backs up `~/.omlx/model_settings.json` and enables `trust_remote_code`, `mtp_enabled`, `vlm_mtp_enabled`, `qwen4_ple_ssd_offload` (`< 60 GB`), `activation_fp16_enabled` (M1/M2), `a8_prefill_min_tokens: 128`, and official sampling (`T=1.0, top_p=0.95, top_k=20`).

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

Point your agent (`pi`, Claude Code, Codex, Antigravity, etc.) at this branch (`m1-m2`) and tell it to follow [`AGENTS.md`](AGENTS.md) — it inspects chip, macOS version, and unified memory, automatically chooses **Path A (`nanoattention` + DFlash2)** on 64 GB+ or **Path B (`oMLX` + SSD PLE offload)** on 24–48 GB, backs up configs before editing, and verifies live responses.

## Credits & Licenses

> **Standing on the shoulders of giants.** Zero model weights, drafters, or upstream inference engines are hosted here — see [`CREDITS.md`](CREDITS.md) for complete acknowledgements and upstream licenses.

- **`nanoattention` engine:** [Rach (`justrach`) — `justrach/nanoattention`](https://github.com/justrach/nanoattention)
- **DFlash2 drafter:** [RadixArk — `RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- **`oMLX` engine & oQ quantization:** [Jun Kim (`jundot`) & oMLX contributors — `jundot/omlx`](https://github.com/jundot/omlx) (Apache-2.0)
- **Base model:** [Qwen Team — `Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0)
- **MLX checkpoints:** [`mlx-community`](https://huggingface.co/mlx-community) (`Qwen4-35B-A3B-4bit`, `oQ3e-mtp`, `oQ4e-mtp`, `oQ6e-mtp`, `oQ8e-mtp`)
- **Framework & CLI agent:** [Apple MLX](https://github.com/ml-explore/mlx) · [Mario Zechner — `pi-mono`](https://github.com/badlogic/pi-mono)
