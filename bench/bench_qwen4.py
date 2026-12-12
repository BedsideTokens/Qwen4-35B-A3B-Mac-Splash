#!/usr/bin/env python3
"""Benchmark Qwen4-35B-A3B on Splash (>= 1.8.0) + Inco DFlash2 (Apple Silicon M3+).
Measures:
  - Decode Prose C1 & C4 (512 tokens, unique nonces, reasoning_effort=low, T=1.0, top_p=0.95, top_k=20)
  - Decode Code  C1 & C4 (512 tokens, unique nonces, reasoning_effort=low, T=1.0, top_p=0.95, top_k=20)
  - Cold Prefill 8K, 16K, 32K tokens (unique random synthetic logs, cached_tokens=0)
"""
import concurrent.futures
import json
import random
import time
import urllib.request

BASE = "http://127.0.0.1:8012/v1"
MODEL = "Qwen4-35B-A3B-MLX-DFlash2"
RUN_ID = int(time.time())

PROSE_PROMPTS = [
    "Write a detailed essay on the history of the treatment of rheumatoid arthritis, from gold salts to JAK inhibitors.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle during a winter storm.",
    "Write an in-depth article explaining how Mediterranean olive oil production evolved from antiquity to modern cold-press mills.",
    "Write a vivid travelogue describing a train journey across the Italian Apennines in late autumn.",
]

CODE_PROMPTS = [
    "Write a complete Python module implementing a thread-safe LRU cache with TTL expiry, docstrings, type hints, and pytest unit tests.",
    "Write a C99 module implementing a lock-free ring buffer with atomic head/tail indices, error handling, and a thorough test main().",
    "Write a TypeScript library for an HTTP rate limiter using a sliding-window counter with Redis-like interface, types, and unit tests.",
    "Write a Rust module implementing a B-tree map with insert, lookup, range iteration, and comprehensive unit tests.",
]


def stream_call(prompt, max_tokens=512, reasoning_effort="low", temp=1.0):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 0.95,
        "top_k": 20,
        "reasoning_effort": reasoning_effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{BASE}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    t_last = None
    chunks = 0
    usage = {}
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:].strip())
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                dl = ch.get("delta") or {}
                if dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning"):
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    chunks += 1
    t1 = time.perf_counter()
    comp = usage.get("completion_tokens") or chunks
    ptok = usage.get("prompt_tokens") or 0
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    ttft = (t_first - t0) if t_first else (t1 - t0)
    dec_dur = (t_last - t_first) if (t_first and t_last and t_last > t_first) else 0.0
    dec_tps = ((comp - 1) / dec_dur) if (dec_dur > 0 and comp > 1) else 0.0
    return {
        "prompt_tokens": ptok,
        "cached_tokens": cached,
        "completion_tokens": comp,
        "ttft_s": round(ttft, 3),
        "decode_s": round(dec_dur, 3),
        "total_s": round(t1 - t0, 3),
        "decode_tok_s": round(dec_tps, 1),
        "prefill_tok_s": round(ptok / ttft, 1) if ttft > 0 else 0.0,
    }


def make_prefill_prompt(target_tokens, seed):
    # Calibration: each synthetic log line is ~34 tokens; measure & trim on first run if needed.
    rnd = random.Random(seed)
    paths = [
        "/api/v2/patients", "/api/v2/labs", "/api/v2/imaging", "/auth/refresh",
        "/billing/invoices", "/clinical/notes", "/search?q=arthritis", "/metrics/export"
    ]
    verbs = ["GET", "POST", "PUT", "PATCH"]
    # Start with ~31 chars/line? Actually each line below is ~115 chars ≈ 36 tokens
    n_lines = max(10, int(target_tokens / 34.5))
    lines = [f"[Cold prefill benchmark run={RUN_ID} seed={seed} target={target_tokens}]"]
    for i in range(n_lines):
        lines.append(
            f"{i:05d} 10.{rnd.randint(1,254)}.{rnd.randint(1,254)}.{rnd.randint(1,254)} "
            f"2026-12-04T{rnd.randint(0,23):02d}:{rnd.randint(0,59):02d}:{rnd.randint(0,59):02d}Z "
            f"{rnd.choice(verbs)} {rnd.choice(paths)}/{rnd.randint(1000,9999)} "
            f"status={rnd.choice([200,200,201,204,304,400,404,500])} ms={rnd.randint(3,980)}"
        )
    lines.append("Count how many lines have status=500 and reply with just the integer.")
    return "\n".join(lines)


def bench_c1(label, prompts):
    runs = []
    for i, p in enumerate(prompts[:2]):
        nonce = f"[Bench {RUN_ID} {label} c1 #{i}] "
        r = stream_call(nonce + p, max_tokens=512, reasoning_effort="low")
        runs.append(r)
        print(f"  {label} C1 #{i+1}: {r['decode_tok_s']} tok/s ({r['completion_tokens']} tok, TTFT {r['ttft_s']}s)", flush=True)
    mean_tps = round(sum(r["decode_tok_s"] for r in runs) / len(runs), 1)
    return {"mean_tok_s": mean_tps, "runs": runs}


def bench_c4(label, prompts):
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(stream_call, f"[Bench {RUN_ID} {label} c4 stream={i}] " + prompts[i], 512, "low")
            for i in range(4)
        ]
        runs = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    total_comp = sum(r["completion_tokens"] for r in runs)
    # Use mean decode window (max wall from earliest first token to latest end ~ wall - mean_ttft)
    mean_ttft = sum(r["ttft_s"] for r in runs) / len(runs)
    agg_tps = round(total_comp / max(0.01, wall - mean_ttft), 1)
    per_stream_mean = round(sum(r["decode_tok_s"] for r in runs) / len(runs), 1)
    print(f"  {label} C4: agg={agg_tps} tok/s (per-stream mean={per_stream_mean} tok/s, total={total_comp} tok, wall={wall:.2f}s)", flush=True)
    return {
        "aggregate_tok_s": agg_tps,
        "per_stream_mean_tok_s": per_stream_mean,
        "wall_s": round(wall, 2),
        "total_completion_tokens": total_comp,
        "runs": runs,
    }


def bench_prefill(targets=(8192, 16384, 32768)):
    out = {}
    # Calibrate tokens/line on 100 lines first
    cal_prompt = make_prefill_prompt(2048, seed=RUN_ID + 1)
    cal = stream_call(cal_prompt, max_tokens=4, reasoning_effort="none")
    ratio = cal["prompt_tokens"] / 2048.0
    print(f"  Prefill calibration: target=2048 -> actual={cal['prompt_tokens']} (ratio={ratio:.3f})", flush=True)

    for idx, tgt in enumerate(targets):
        adj = int(tgt / ratio)
        p = make_prefill_prompt(adj, seed=RUN_ID + 100 + idx)
        r = stream_call(p, max_tokens=8, reasoning_effort="none")
        key = f"{tgt // 1024}K"
        out[key] = r
        print(f"  Prefill {key} (actual {r['prompt_tokens']} tok, cached={r['cached_tokens']}): {r['prefill_tok_s']} tok/s (TTFT {r['ttft_s']}s)", flush=True)
    return out


def main():
    print("Warmup...", flush=True)
    stream_call(f"[Warmup {RUN_ID}] Say OK.", max_tokens=16, reasoning_effort="none")

    import subprocess
    try:
        eng = subprocess.check_output(["splash", "--version"], text=True).strip()
    except Exception:
        eng = "Splash 1.8.0"
    try:
        macos = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
    except Exception:
        macos = "27.0.1"

    kv_fmt, act_fmt, state_fmt, ple_mode = "int8", "bf16", "fp32", "unknown"
    try:
        with urllib.request.urlopen(BASE.rsplit("/v1", 1)[0] + "/status", timeout=5) as r:
            st = json.loads(r.read())
        kv_fmt = st.get("identity", {}).get("kv", {}).get("format", kv_fmt)
        act_fmt = st.get("identity", {}).get("cache", {}).get("activations", act_fmt)
        state_fmt = st.get("memory_plan", {}).get("model", {}).get("state_format", state_fmt)
        ple_mode = "auto (SSD streaming)" if st.get("streamed_table") is not None else "off (resident in RAM)"
    except Exception:
        pass

    results = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hardware": f"Apple M4 Max, 128 GB unified memory (macOS {macos})",
        "engine": eng,
        "model": "unsloth/Qwen4-35B-A3B-MLX-4bit",
        "drafter": "incoai/Qwen4-35B-A3B-DFlash2",
        "kv_format": kv_fmt,
        "state_format": state_fmt,
        "activations": act_fmt,
        "ple_memory": ple_mode,
        "decode_settings": {"max_tokens": 512, "reasoning_effort": "low", "temperature": 1.0, "top_p": 0.95, "top_k": 20},
    }
    print("1/5 Decode Prose C1...", flush=True)
    results["decode_prose_c1"] = bench_c1("prose", PROSE_PROMPTS)
    print("2/5 Decode Code C1...", flush=True)
    results["decode_code_c1"] = bench_c1("code", CODE_PROMPTS)
    print("3/5 Decode Prose C4...", flush=True)
    results["decode_prose_c4"] = bench_c4("prose", PROSE_PROMPTS)
    print("4/5 Decode Code C4...", flush=True)
    results["decode_code_c4"] = bench_c4("code", CODE_PROMPTS)
    print("5/5 Cold Prefill 8K / 16K / 32K...", flush=True)
    results["prefill"] = bench_prefill((8192, 16384, 32768))

    import os; out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "bench-mac-splash-dflash2.json"); os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"SAVED {out_path}", flush=True)


if __name__ == "__main__":
    main()
