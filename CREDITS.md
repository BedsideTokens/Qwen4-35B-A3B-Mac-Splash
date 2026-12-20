# Credits, Acknowledgements & Upstream Licenses

> **Standing on the shoulders of giants.**
> This repository is strictly an unofficial, lightweight community wrapper and benchmark report for running Qwen4-35B-A3B on Apple Silicon (M3+ / macOS 26.4+). **Zero model weights, zero quantized checkpoints, zero speculative drafters, and zero inference-engine kernels are authored or hosted here.** Every ounce of engineering credit belongs to the remarkable creators and open-source communities below.

---

## Primary Creators (All Credit Belongs Here)

### 1. Inco AI — Creators of [Splash](https://github.com/incoai/splash) & [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)
Everything in this recipe runs on **[Splash](https://github.com/incoai/splash)** (`1.9.0`, Apache License 2.0) — Inco AI's native Apple Silicon Metal inference engine (Apple M3+, macOS 26.4+) paired with Inco AI's long-context fine-tuned DFlash 2 drafter (`incoai/Qwen4-35B-A3B-DFlash2`, Apache-2.0), featuring:
- Native `Qwen4-35B-A3B` support with 1M context window (`1,048,576` tokens), specialized Metal kernels (including M3/M4 tile and sparse-attention optimizations in `1.8.0`–`1.9.0`), and automatic memory planning
- Built-in **DFlash 2** parallel block speculative decoding (`7` draft proposals / `8`-token verification window, adaptive `--verify-rows auto`)
- Up to 64 concurrent requests (`--max-concurrent-requests`), `--decode-gap` prompt step control, `--gpu-share` Energy Mode, runtime PEFT `--lora`, and `oQh v2` support
- Full in-RAM PLE residency (`--ple-memory off` on 96–128 GB Macs) or automatic SSD PLE n-gram streaming (`--ple-memory auto` + `--ple-file-cache on`), `int8`/`nvfp4` KV cache, SSD-backed persistent prefix/state caching, `--strict-thinking on|auto|off`, and low-footprint `--idle-release`
- OpenAI Chat Completions / Responses and Anthropic Messages APIs plus built-in coding-agent launchers (`splash pi`, `splash claude`, `splash codex`, `splash opencode`)
- **Repository:** [github.com/incoai/splash](https://github.com/incoai/splash) · **Drafter:** [huggingface.co/incoai/Qwen4-35B-A3B-DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)

### 2. Qwen Team (Alibaba Cloud) — Creators of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
Deepest gratitude to the **Qwen Team** for releasing **`Qwen4-35B-A3B`** under Apache License 2.0 — pioneering the hybrid Gated DeltaNet + Qwen Sparse Attention (QSA) + Per-Layer N-gram Embedding (PLE) architecture, native 1M context window, and official `encoding_qwen4.py` chat/tool/reasoning protocol.
- **Model:** [huggingface.co/Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)

### 3. Unsloth — Creators of [`unsloth/Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit)
Thanks to **Unsloth** for their high-quality mixed-precision 4-bit/8-bit affine MLX quantization (`33 GiB` on disk) and their full suite of Dynamic GGUF checkpoints (`UD-IQ2_M` through `UD-Q8_K_XL`) that make Qwen4-35B-A3B practical across 16–128 GB Apple Silicon Macs.
- **Checkpoint:** [huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit)

### 4. RadixArk — Original Creators of [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
Special thanks to **RadixArk** for releasing the original `0.79 GiB` (395M-parameter) **DFlash 2** causal block speculative drafter for Qwen4-35B-A3B — the foundation for `incoai/Qwen4-35B-A3B-DFlash2` — enabling 2–5× accepted tokens per decode cycle on Apple Silicon.
- **Original Drafter:** [huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

---

## Ecosystem & Tooling

- **[Apple MLX & `mlx-community`](https://huggingface.co/mlx-community)** — MLX quantization ecosystem and vision-enabled MLX checkpoints (`mlx-community/Qwen4-35B-A3B-4bit`, `6bit`).
- **[Jundot (`oQh v2` / `oMLX`)](https://huggingface.co/Jundot/Qwen4-35B-A3B-oQ3h-mtp)** — compact `oQh v2` Qwen4 quantization supported in Splash `1.8.2+` and `oMLX` on the `m1-m2` branch.
- **[Mario Zechner & `pi-mono`](https://github.com/badlogic/pi-mono)** — `@mariozechner/pi-coding-agent`, the open-source CLI coding agent wired and verified with this recipe.
- **[Hugging Face (`huggingface_hub`)](https://github.com/huggingface/huggingface_hub)** — model distribution and Xet accelerated downloads.

---

## Non-Affiliation Notice & Licenses

- This repository is an independent, unofficial community recipe. It is **not affiliated with, sponsored by, or endorsed by** Inco AI, Alibaba Cloud / Qwen, Unsloth, RadixArk, Apple, Jundot, or `pi-mono`.
- The wrapper scripts (`start-splash.sh`, `bench/bench_qwen4.py`, `pi/models-snippet.json`) and documentation in this repository are released under the [MIT License](LICENSE).
- `Qwen/Qwen4-35B-A3B`, `unsloth/Qwen4-35B-A3B-MLX-4bit`, `incoai/Qwen4-35B-A3B-DFlash2`, `RadixArk/Qwen4-35B-A3B-Dflash2`, and `incoai/splash` remain strictly governed by their respective upstream licenses.
