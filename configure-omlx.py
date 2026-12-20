#!/usr/bin/env python3
"""Configure ~/.omlx/model_settings.json for Qwen4-35B-A3B (oQh/oQe + DFlash2 or Lightning MTP) on Apple M1/M2 Macs (>= 24 GB, oMLX >= 0.8.7).

Safely backs up an existing ~/.omlx/model_settings.json before merging the Qwen4 entry,
preserving all other model configurations.

Usage:
  python3 configure-omlx.py                                                    # auto-detects RAM & M1/M2 chip (Lightning MTP default)
  python3 configure-omlx.py --model-id Qwen4-35B-A3B-oQ3h-mtp                  # 24 GB oQh v2 trellis checkpoint
  python3 configure-omlx.py --drafter dflash --dflash-draft RadixArk/Qwen4-35B-A3B-Dflash2
  python3 configure-omlx.py --ple-offload on --fp16-act on                     # force SSD PLE offload + FP16 activations
  python3 configure-omlx.py --dry-run                                          # print merged entry without writing
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_DFLASH_DRAFT = "RadixArk/Qwen4-35B-A3B-Dflash2"


def detect_hardware():
    brand = ""
    mem_gb = 0.0
    try:
        brand = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        pass
    try:
        mem_bytes = int(subprocess.check_output(
            ["sysctl", "-n", "hw.memsize"], text=True, stderr=subprocess.DEVNULL
        ).strip())
        mem_gb = mem_bytes / (1024 ** 3)
    except Exception:
        pass
    is_m1_m2 = bool(re.search(r"Apple\s+M[12]([^0-9]|$)", brand))
    return brand, mem_gb, is_m1_m2


def recommended_model_id(mem_gb: float) -> str:
    if mem_gb > 0 and mem_gb < 30:
        return "Qwen4-35B-A3B-oQ3h-mtp"
    if mem_gb >= 90:
        return "Qwen4-35B-A3B-oQ6e-mtp"
    return "Qwen4-35B-A3B-oQ4e-mtp"


def should_offload_ple(mode: str, mem_gb: float, model_id: str) -> bool:
    if mode == "on":
        return True
    if mode == "off":
        return False
    # Auto:
    # - oQ3h-mtp / oQ3e-mtp: ~28.8 GiB full -> ~16.9 GiB with SSD PLE offload (required on 24-36 GB)
    # - oQ4h-mtp / oQ4e-mtp: ~32.8 GiB full -> ~20.9 GiB with SSD PLE offload (required on 32-48 GB; optional on 64 GB+)
    # - oQ6h-mtp / oQ6e-mtp / oQ8e-mtp: >=45.2 GiB full -> >=28.7 GiB with SSD PLE offload (required on 48-64 GB; optional on 96 GB+)
    if mem_gb <= 0:
        return True
    mid = model_id.lower()
    if "oq6" in mid or "oq8" in mid:
        return mem_gb < 90
    return mem_gb < 60


def should_enable_fp16_act(mode: str, is_m1_m2: bool) -> bool:
    if mode == "on":
        return True
    if mode == "off":
        return False
    # M1/M2 benefit from Float16 activations in oMLX 0.8.4+
    return is_m1_m2


def build_model_entry(
    ple_offload: bool,
    fp16_act: bool,
    drafter: str,
    dflash_draft: str,
    dflash_quant: bool,
) -> dict:
    # In oMLX 0.8.7, dflash_enabled is mutually exclusive with mtp_enabled / vlm_mtp_enabled.
    entry = {
        "trust_remote_code": True,
        "qwen4_ple_ssd_offload": ple_offload,
        "activation_fp16_enabled": fp16_act,
        "a8_prefill_min_tokens": 128,
        "preserve_thinking": True,
        "cache_reasoning_output": True,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "force_sampling": False,
    }
    if drafter == "dflash":
        entry.update({
            "dflash_enabled": True,
            "dflash_draft_model": dflash_draft or DEFAULT_DFLASH_DRAFT,
            "dflash_draft_quant_enabled": dflash_quant,
            "mtp_enabled": False,
            "vlm_mtp_enabled": False,
        })
    elif drafter == "mtp":
        entry.update({
            "dflash_enabled": False,
            "mtp_enabled": True,
            "vlm_mtp_enabled": True,
        })
    else:
        entry.update({
            "dflash_enabled": False,
            "mtp_enabled": False,
            "vlm_mtp_enabled": False,
        })
    return entry


def main():
    ap = argparse.ArgumentParser(description="Configure oMLX 0.8.7+ model_settings.json for Qwen4-35B-A3B on M1/M2 Macs.")
    ap.add_argument("--settings", default=os.path.expanduser("~/.omlx/model_settings.json"),
                    help="Path to oMLX model_settings.json (default: ~/.omlx/model_settings.json)")
    ap.add_argument("--model-id", default=None,
                    help="Model subdirectory name under ~/.omlx/models (default: auto-selected by RAM)")
    ap.add_argument("--ple-offload", choices=("auto", "on", "off"), default="auto",
                    help="SSD N-gram PLE offload (default: auto = on for <60 GB, or <90 GB for oQ6*/oQ8*)")
    ap.add_argument("--fp16-act", choices=("auto", "on", "off"), default="auto",
                    help="Float16 activations for faster M1/M2 expert kernels (default: auto = on for M1/M2)")
    ap.add_argument("--drafter", choices=("mtp", "dflash", "none"), default=None,
                    help="Speculative drafter: mtp (bundled 2B Lightning MTP), dflash (oMLX 0.8.7+ DFlash2, mutually exclusive with MTP), or none")
    ap.add_argument("--dflash-draft", default=None,
                    help=f"DFlash2 draft path or HF repo (implies --drafter dflash if --drafter not set; default: {DEFAULT_DFLASH_DRAFT})")
    ap.add_argument("--dflash-bf16", action="store_true",
                    help="Keep DFlash draft in BF16 instead of oMLX 0.8.7's default 4-bit quantized load")
    ap.add_argument("--no-mtp", action="store_true", help="Legacy alias for --drafter none")
    ap.add_argument("--dry-run", action="store_true", help="Print planned config without modifying disk")
    args = ap.parse_args()

    if args.drafter is not None:
        drafter = args.drafter
    elif args.no_mtp:
        drafter = "none"
    elif args.dflash_draft:
        drafter = "dflash"
    else:
        drafter = "mtp"

    brand, mem_gb, is_m1_m2 = detect_hardware()
    model_id = args.model_id or recommended_model_id(mem_gb)
    ple_offload = should_offload_ple(args.ple_offload, mem_gb, model_id)
    fp16_act = should_enable_fp16_act(args.fp16_act, is_m1_m2)

    entry = build_model_entry(
        ple_offload=ple_offload,
        fp16_act=fp16_act,
        drafter=drafter,
        dflash_draft=args.dflash_draft or DEFAULT_DFLASH_DRAFT,
        dflash_quant=not args.dflash_bf16,
    )

    settings_path = Path(args.settings)
    if settings_path.exists():
        data = json.loads(settings_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            print(f"ERROR: {settings_path} is not a JSON object", file=sys.stderr)
            return 1
    else:
        data = {"version": 2, "models": {}}

    models = data.setdefault("models", {})
    existing = models.get(model_id, {})
    merged = {**existing, **entry}
    models[model_id] = merged

    print(f"Hardware   : {brand or 'unknown'} ({mem_gb:.0f} GB unified memory)" if mem_gb else f"Hardware   : {brand or 'non-macOS / unknown'}")
    print(f"Model ID   : {model_id}")
    print(f"PLE offload: {ple_offload} (qwen4_ple_ssd_offload)")
    print(f"FP16 act   : {fp16_act} (activation_fp16_enabled)")
    if drafter == "dflash":
        print(f"Drafter    : dflash ({merged['dflash_draft_model']}, quant_4bit={merged['dflash_draft_quant_enabled']})")
    elif drafter == "mtp":
        print("Drafter    : mtp (mtp_enabled + vlm_mtp_enabled)")
    else:
        print("Drafter    : none")
    print(f"Target file: {settings_path}")

    if args.dry_run:
        print("\n[dry-run] Planned entry:")
        print(json.dumps({model_id: merged}, indent=2))
        return 0

    settings_path.parent.mkdir(parents=True, exist_ok=True)
    if settings_path.exists():
        backup = settings_path.with_name(f"{settings_path.name}.bak-{time.strftime('%Y%m%d-%H%M%S')}")
        shutil.copy2(settings_path, backup)
        print(f"Backup     : {backup}")

    settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("Saved successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
