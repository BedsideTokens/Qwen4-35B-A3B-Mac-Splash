# Credits, Acknowledgements & Upstream Licenses

> **Standing on the shoulders of giants.**
> This branch (`m1-m2`) is strictly an unofficial, lightweight community wrapper and configuration guide for running Qwen4-35B-A3B on Apple M1 / M2 Macs (24 GB+) using oMLX and Lightning MTP. **Zero model weights, zero quantized checkpoints, zero speculative drafters, and zero inference-engine kernels are authored or hosted here.** Every ounce of engineering credit belongs to the remarkable creators and open-source communities below.

---

## Primary Creators (All Credit Belongs Here)

### 1. Jun Kim (`jundot`) & the [oMLX](https://github.com/jundot/omlx) Contributors
Everything in this M1/M2 branch runs on **[oMLX](https://github.com/jundot/omlx)** (`v0.8.5+`, Apache License 2.0) — the open-source Apple Silicon MLX inference server (supporting **Apple M1, M2, M3, M4, M5+** from **macOS 15.0 Sequoia** onward):
- Day-0 `Qwen4-35B-A3B` (`qwen4_moe`) runtime (`jundot/omlx#5921`) with native tiktoken/segment chat rendering and vision input
- **Lightning MTP** speculative decoding using the model's bundled 2B MTP head
- **SSD N-gram PLE Offload** (`qwen4_ple_ssd_offload`) keeping the 12.8 GB n-gram table on SSD so 24–48 GB Macs run cleanly
- **Float16 Activations** (`activation_fp16_enabled`) unlocking faster expert kernels on **Apple M1 and M2** Macs
- **INT8 Activation Prefill**, batched prompt prefill, tiered hot-RAM + paged-SSD KV cache, and **oQ** sensitivity-calibrated mixed-precision quantization (`jundot/omlx#4930`, `#5292`)
- **Repository & Website:** [github.com/jundot/omlx](https://github.com/jundot/omlx) · [omlx.ai](https://omlx.ai)

### 2. Qwen Team (Alibaba Cloud) — Creators of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
Deepest gratitude to the **Qwen Team** for releasing **`Qwen4-35B-A3B`** under Apache License 2.0 — pioneering the hybrid Gated DeltaNet + Qwen Sparse Attention (QSA) + Per-Layer N-gram Embedding (PLE) architecture, native 1M context window, bundled 2B MTP module, vision encoder, and official `encoding_qwen4.py` chat/tool/reasoning protocol.
- **Model:** [huggingface.co/Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)

### 3. `mlx-community` — `oQ*-mtp` Mixed-Precision MLX Checkpoints
Thanks to **`mlx-community`** for publishing the sensitivity-calibrated `oQ` + MTP Qwen4-35B-A3B checkpoints (each preserving the language backbone, n-gram PLE table, vision encoder, and 2B MTP module under Apache-2.0):
- [`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp) (`16.8 GiB` RAM with SSD PLE offload — 24 GB+ Macs)
- [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) (`20.9 GiB` RAM with SSD PLE offload / `32.8 GiB` resident — 32–64 GB Macs)
- [`mlx-community/Qwen4-35B-A3B-oQ6e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ6e-mtp) & [`oQ8e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ8e-mtp) (96–192 GB Ultra Macs)

---

## Ecosystem & Tooling

- **[Apple MLX](https://github.com/ml-explore/mlx)** & **[`mlx-lm`](https://github.com/ml-explore/mlx-lm)** — foundational Apple Silicon array & LLM runtime powering M1–M5 inference.
- **[Mario Zechner & `pi-mono`](https://github.com/badlogic/pi-mono)** — `@mariozechner/pi-coding-agent`, the open-source CLI coding agent wired with this recipe.
- **[Hugging Face (`huggingface_hub`)](https://github.com/huggingface/huggingface_hub)** — model distribution and Xet accelerated downloads.

---

## Non-Affiliation Notice & Licenses

- This repository is an independent, unofficial community recipe. It is **not affiliated with, sponsored by, or endorsed by** Jun Kim / oMLX, Alibaba Cloud / Qwen, `mlx-community`, Apple, or `pi-mono`.
- The wrapper scripts (`configure-omlx.py`, `start-omlx.sh`, `bench/bench_qwen4.py`, `pi/models-snippet.json`) and documentation in this repository are released under the [MIT License](LICENSE).
- `Qwen/Qwen4-35B-A3B`, `mlx-community/Qwen4-35B-A3B-oQ*-mtp`, and `jundot/omlx` remain strictly governed by their respective upstream licenses.
