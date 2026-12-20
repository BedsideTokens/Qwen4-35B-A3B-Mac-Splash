# Credits, Acknowledgements & Upstream Licenses (`m1-m2` Branch)

> **Standing on the shoulders of giants.**
> This branch is strictly an unofficial, lightweight community recipe and benchmark report for running **Qwen4-35B-A3B** on **Apple M1 and M2 Macs (≥ 24 GB)** via **`nanoattention`** (Path A, 64 GB+) and **`oMLX`** (Path B, 24–48 GB & zero-build). **Zero model weights, zero quantized checkpoints, zero speculative drafters, and zero upstream inference engines are hosted here.** Every ounce of credit belongs to the remarkable creators below.

---

## Primary Creators (All Credit Belongs Here)

### 1. Rach (`justrach`) — Creator of [`nanoattention`](https://github.com/justrach/nanoattention) & [`firelang`](https://github.com/justrach/firelang)
Path A achieves **695–757 tok/s** cold 4K prefill, **658 tok/s** cold 12.3K prefill, **27K–36K tok/s** warm `.nkv`/`.df2` cache reload, and **121.4 tok/s** code decode in pure FP32 on Apple M1 Max 64 GB because of **`nanoattention`** (`v0.3.90`, benchmarked on `v0.3.86`) — a razor-lean Zig + Metal + Firelang inference engine for Apple Silicon:
- Native Metal kernels for `Qwen4-35B-A3B` (`qwen4_moe`), Gated DeltaNet (GDN), Qwen Sparse Attention (QSA), Per-Layer N-gram Embeddings (PLE), and pure-FP32 KV/GDN state (`mean_KL = 0.0160`)
- Native **DFlash2** parallel block speculative decoding on Apple M1/M2 (`Apple7`+)
- Default-checked **Firelang NEON ARM64** CPU sampling & speculative kernels (`v0.3.87`–`v0.3.89`)
- Async **`.nkv` / `.df2` KV+GDN+DFlash2 cartridge cache** delivering instant multi-turn and cross-session warm prompt reload
- OpenAI-compatible streaming, reasoning, and tool-calling adapter (`tools/qwen4_adapter.py`)
- **Repository:** [github.com/justrach/nanoattention](https://github.com/justrach/nanoattention)

### 2. RadixArk — Creators of [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
Massive thanks to **RadixArk** for training and openly releasing the **`Qwen4-35B-A3B-Dflash2`** parallel block speculative drafter (`754 MiB`), pushing M1 Max code decode past `120 tok/s` in `nanoattention` and powering `oMLX 0.8.7`'s DFlash2 mode with zero loss in output distribution.
- **Model:** [huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

### 3. Jun Kim (`jundot`) & the [oMLX](https://github.com/jundot/omlx) Contributors
Path B (required on 24–48 GB M1/M2 Macs and zero-compile DMG option on 64 GB+) runs on **[oMLX](https://github.com/jundot/omlx)** (`v0.8.7`, Apache License 2.0):
- Day-0 `Qwen4-35B-A3B` (`qwen4_moe`) runtime (`jundot/omlx#5921`) with native chat rendering and vision input
- **DFlash2** for Qwen4-35B-A3B (`0.8.6`–`0.8.7`, `#6059`, `@avifenesh`, `@dkrisman`) with default 4-bit quantized draft loading (`#6260`)
- **`oQh v2` trellis quantization** (`#6211`, [oQh HF Collection](https://huggingface.co/collections/Jundot/omlx-oqh-high-quality-trellis-quants)) cutting Qwen4 `oQ3h` KL by ~40% vs `oQ3e` for 24 GB Macs
- **Lightning MTP** speculative decoding using the model's bundled 2B MTP head and multi-request speedups (`@iggerask`, `@JeffeyChou`, `@yohann-bearzi`, `@stereosurfer`)
- **SSD N-gram PLE Offload** (`qwen4_ple_ssd_offload`) keeping the n-gram table on SSD so 24–48 GB Macs run cleanly
- **Float16 Activations** (`activation_fp16_enabled`) unlocking faster expert kernels on Apple M1 and M2 Macs, plus INT8 activation prefill and shared concurrent prompt prefix
- **Repository & Website:** [github.com/jundot/omlx](https://github.com/jundot/omlx) · [omlx.ai](https://omlx.ai)

### 4. Qwen Team (Alibaba Cloud) — Creators of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
Deepest gratitude to the **Qwen Team** for releasing **`Qwen4-35B-A3B`** under Apache License 2.0 — pioneering the hybrid Gated DeltaNet + Qwen Sparse Attention (QSA) + Per-Layer N-gram Embedding (PLE) architecture, native 1M context window, bundled 2B MTP module, vision encoder, and official `encoding_qwen4.py` chat/tool/reasoning protocol.
- **Model:** [huggingface.co/Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)

### 5. `mlx-community` & `Jundot` — Uniform `Q4_g64`, `oQe-mtp` & `oQh-mtp` MLX Checkpoints
Thanks to **`mlx-community`** and **`Jundot`** for publishing the uniform 4-bit checkpoint used by `nanoattention` and the calibrated `oQ*-mtp` checkpoints used by `oMLX` (Apache-2.0):
- [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit) (uniform `Q4_g64`, `30 GiB` — required for `nanoattention`)
- [`Jundot/Qwen4-35B-A3B-oQ3h-mtp`](https://huggingface.co/Jundot/Qwen4-35B-A3B-oQ3h-mtp) (`16.94 GiB` RAM with SSD PLE offload — `oQh v2` trellis for 24 GB+ Macs) & [`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp) (`16.82 GiB`)
- [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) & [`Jundot/Qwen4-35B-A3B-oQ4h-mtp`](https://huggingface.co/Jundot/Qwen4-35B-A3B-oQ4h-mtp) (`20.9 GiB` RAM with SSD PLE offload / `32.8 GiB` resident — 32–64 GB Macs)
- [`mlx-community/Qwen4-35B-A3B-oQ6e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ6e-mtp), [`Jundot/Qwen4-35B-A3B-oQ6h-mtp`](https://huggingface.co/Jundot/Qwen4-35B-A3B-oQ6h-mtp), & [`mlx-community/Qwen4-35B-A3B-oQ8e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ8e-mtp) (96–192 GB Ultra Macs)

---

## Ecosystem & Tooling

- **[Apple MLX](https://github.com/ml-explore/mlx)** & **[`mlx-lm`](https://github.com/ml-explore/mlx-lm)** — foundational Apple Silicon array & LLM runtime.
- **[Zig](https://ziglang.org/)** — systems toolchain building `nanoattention`.
- **[Mario Zechner & `pi-mono`](https://github.com/badlogic/pi-mono)** — `@mariozechner/pi-coding-agent`, the open-source CLI coding agent wired with this recipe.
- **[Hugging Face (`huggingface_hub` & `transformers`)](https://github.com/huggingface/huggingface_hub)** — model distribution and Qwen4 tokenizer support.

---

## Non-Affiliation Notice & Licenses

- This repository is an independent, unofficial community recipe. It is **not affiliated with, sponsored by, or endorsed by** `justrach`, RadixArk, Jun Kim / oMLX, Alibaba Cloud / Qwen, `mlx-community`, Apple, or `pi-mono`.
- The wrapper scripts (`start-nanoattention.sh`, `start-omlx.sh`, `configure-omlx.py`, `bench/bench_qwen4.py`, `pi/models-snippet*.json`), M1 Max prefill patch (`patches/m1max-32core-prefill.patch`), and documentation in this repository are released under the [MIT License](LICENSE).
- `Qwen/Qwen4-35B-A3B`, `mlx-community/Qwen4-35B-A3B-*`, `Jundot/Qwen4-35B-A3B-*`, `RadixArk/Qwen4-35B-A3B-Dflash2`, `justrach/nanoattention`, and `jundot/omlx` remain strictly governed by their respective upstream licenses.
