#!/usr/bin/env python3
"""One-time conversion of google/gemma-4-12B-it (24 GB BF16) -> local pre-quantized NF4 cache (~7.5 GB).

Why this matters on RX 9070 XT (16 GB VRAM) + 30 GB RAM:
  On-the-fly BF16 -> NF4 quantization spikes PyTorch ROCm reserved VRAM to ~14.6 GiB and reads
  24 GB of safetensors into page cache, which can spill into AMDGPU GTT/swap when other apps run.
  Loading a pre-quantized NF4 checkpoint instead keeps peak reserved VRAM near ~7.5 GiB, cuts
  host RAM usage dramatically, and loads in a few seconds.
"""

from __future__ import annotations

import argparse
import gc
import pathlib
import time

import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig

DEFAULT_SRC = "google/gemma-4-12B-it"
DEFAULT_DST = pathlib.Path("cache/gemma-4-12B-it-nf4")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create local pre-quantized NF4 cache of Gemma 4 12B")
    parser.add_argument("--src", type=str, default=DEFAULT_SRC)
    parser.add_argument("--dst", type=pathlib.Path, default=DEFAULT_DST)
    args = parser.parse_args()

    torch.cuda.set_device(0)
    print(f"Quantizing {args.src} -> {args.dst} (NF4 double-quant, compute=bfloat16)...")
    t0 = time.perf_counter()

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    processor = AutoProcessor.from_pretrained(args.src)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.src,
        quantization_config=bnb_config,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
    )
    gc.collect()
    torch.cuda.empty_cache()

    alloc_gb = torch.cuda.memory_allocated(0) / (1024**3)
    resv_gb = torch.cuda.memory_reserved(0) / (1024**3)
    print(f"Loaded in {time.perf_counter() - t0:.1f}s | VRAM alloc={alloc_gb:.2f} GiB, resv={resv_gb:.2f} GiB")

    args.dst.mkdir(parents=True, exist_ok=True)
    t1 = time.perf_counter()
    model.save_pretrained(args.dst, max_shard_size="4GB")
    processor.save_pretrained(args.dst)
    print(f"Saved pre-quantized NF4 checkpoint to {args.dst} in {time.perf_counter() - t1:.1f}s")

    total_gb = sum(p.stat().st_size for p in args.dst.rglob("*") if p.is_file()) / (1024**3)
    print(f"Total on-disk size: {total_gb:.2f} GiB")


if __name__ == "__main__":
    main()
