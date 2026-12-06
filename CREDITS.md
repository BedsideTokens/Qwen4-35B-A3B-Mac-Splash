# Credits

This recipe builds on the work of the following teams and projects:

- **Qwen Team (Alibaba Cloud)** — [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0): base hybrid Gated DeltaNet / Qwen Sparse Attention MoE model, 1M native context, per-layer n-gram embeddings (PLE), and Qwen4 encoder/tokenizer.
- **Unsloth** — [`unsloth/Qwen4-35B-A3B-MLX-4bit`](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit): mixed-precision 4-bit/8-bit affine MLX quantization for Apple Silicon.
- **RadixArk** — [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2): 395M-parameter DFlash2 parallel block speculative drafter (7 draft proposals / 8-token verification window).
- **Jason Titus (`@sliderforthewin` / `jasontitus`)** — [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (MIT), [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen), and [`jasontitus/loopedqwen-next`](https://github.com/jasontitus/loopedqwen-next): open-channel pure-recurrence adapter (`mlx/default_t2` & `mlx/default_t3`, ~24 MB, zero layer LoRAs, untouched base weights) looping middle layers `L12..27` for `T=2` or `T=3` passes per token.
- **Inco AI (Splash)** — [`incoai/splash`](https://github.com/incoai/splash) (Apache-2.0): Splash 1.7.7 Apple Silicon Metal inference engine with Qwen4-35B-A3B, native `--loop-adapter` support (`#979`), DFlash2 block drafting mapped to the final loop pass, multi-turn reply-state caching (`#988`), int8 KV cache, and persistent prefix cache.
- **pi-mono** — [`badlogic/pi-mono`](https://github.com/badlogic/pi-mono): coding/agent CLI used for integration testing.
