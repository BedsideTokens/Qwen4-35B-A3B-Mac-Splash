# Credits, Acknowledgements & Upstream Licenses

> **Standing on the shoulders of giants.**
> This branch (`m1-m2`) is strictly an unofficial, lightweight community wrapper, configuration guide, and small optional M1 Max prefill patch for running Qwen4-35B-A3B on Apple M1 / M2 Macs (24 GB+) using `nanoattention` + DFlash2 (64 GB+) and `oMLX` + Lightning MTP (24–192 GB). **Zero model weights, zero quantized checkpoints, zero speculative drafters, and zero upstream inference engines are hosted here.** Every ounce of core engineering credit belongs to the remarkable creators and open-source communities below.

---

## Primary Creators (All Credit Belongs Here)

### 1. Rach (`justrach`) & [`nanoattention`](https://github.com/justrach/nanoattention)
Path A (64 GB+ M1/M2 Max & Ultra) runs on **[`justrach/nanoattention`](https://github.com/justrach/nanoattention)** (`v0.3.86`), the ultra-lean Zig + Metal inference engine for Apple Silicon:
- Native Metal kernels for `Qwen4-35B-A3B` (`qwen4_moe`), Gated DeltaNet (GDN), Qwen Sparse Attention (QSA), Per-Layer N-gram Embeddings (PLE), and pure-FP32 KV/GDN state (`mean_KL = 0.0160`)
- Native **DFlash2** parallel block speculative decoding on Apple M1/M2 (`Apple7`+)
- Async **`.nkv` / `.df2` KV+GDN+DFlash2 cartridge cache** delivering instant multi-turn and cross-session warm prompt reload
- OpenAI-compatible streaming, reasoning, and tool-calling adapter (`tools/qwen4_adapter.py`)
- **Repository:** [github.com/justrach/nanoattention](https://github.com/justrach/nanoattention)

### 2. RadixArk — Creators of [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
Massive thanks to **RadixArk** for training and openly releasing the **`Qwen4-35B-A3B-Dflash2`** parallel block speculative drafter (`754 MiB`), pushing M1 Max code decode past `120 tok/s` with zero loss in output distribution.
- **Model:** [huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

### 3. Jun Kim (`jundot`) & the [oMLX](https://github.com/jundot/omlx) Contributors
Path B (required on 24–48 GB M1/M2 Macs and zero-compile DMG option on 64 GB+) runs on **[oMLX](https://github.com/jundot/omlx)** (`v0.8.5+`, Apache License 2.0):
- Day-0 `Qwen4-35B-A3B` (`qwen4_moe`) runtime (`jundot/omlx#5921`) with native chat rendering and vision input
- **Lightning MTP** speculative decoding using the model's bundled 2B MTP head
- **SSD N-gram PLE Offload** (`qwen4_ple_ssd_offload`) keeping the 12.8 GB n-gram table on SSD so 24–48 GB Macs run cleanly
- **Float16 Activations** (`activation_fp16_enabled`) unlocking faster expert kernels on Apple M1 and M2 Macs
- **INT8 Activation Prefill**, tiered hot-RAM + paged-SSD KV cache, and **oQ** sensitivity-calibrated mixed-precision quantization
- **Repository & Website:** [github.com/jundot/omlx](https://github.com/jundot/omlx) · [omlx.ai](https://omlx.ai)

### 4. Qwen Team (Alibaba Cloud) — Creators of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
Deepest gratitude to the **Qwen Team** for releasing **`Qwen4-35B-A3B`** under Apache License 2.0 — pioneering the hybrid Gated DeltaNet + Qwen Sparse Attention (QSA) + Per-Layer N-gram Embedding (PLE) architecture, native 1M context window, bundled 2B MTP module, vision encoder, and official `encoding_qwen4.py` chat/tool/reasoning protocol.
- **Model:** [huggingface.co/Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)

### 5. `mlx-community` — Uniform `Q4_g64` & `oQ*-mtp` MLX Checkpoints
Thanks to **`mlx-community`** for publishing both the uniform 4-bit checkpoint used by `nanoattention` and the sensitivity-calibrated `oQ*-mtp` checkpoints used by `oMLX` (Apache-2.0):
- [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit) (uniform `Q4_g64`, `30 GiB` — required for `nanoattention`)
- [`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp) (`16.8 GiB` RAM with SSD PLE offload — 24 GB+ Macs)
- [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) (`20.9 GiB` RAM with SSD PLE offload / `32.8 GiB` resident — 32–64 GB Macs)
- [`mlx-community/Qwen4-35B-A3B-oQ6e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ6e-mtp) & [`oQ8e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ8e-mtp) (96–192 GB Ultra Macs)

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
- `Qwen/Qwen4-35B-A3B`, `mlx-community/Qwen4-35B-A3B-*`, `RadixArk/Qwen4-35B-A3B-Dflash2`, `justrach/nanoattention`, and `jundot/omlx` remain strictly governed by their respective upstream licenses.
