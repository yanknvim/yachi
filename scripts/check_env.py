#!/usr/bin/env python3
"""Stage 0 environment & ROCm/RX 9070 XT sanity check for Yachi-12B."""

from __future__ import annotations

import platform
import sys
import time


def check_torch() -> None:
    import torch

    print(f"Python       : {sys.version.split()[0]} ({platform.machine()})")
    print(f"PyTorch      : {torch.__version__}")
    print(f"ROCm (HIP)   : {getattr(torch.version, 'hip', None)}")
    print(f"GPU available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("  [ERROR] torch.cuda.is_available() is False!")
        sys.exit(1)

    count = torch.cuda.device_count()
    print(f"Device count : {count}")
    for i in range(count):
        props = torch.cuda.get_device_properties(i)
        vram_gb = props.total_memory / (1024**3)
        gcn = getattr(props, "gcnArchName", "unknown")
        print(f"  [{i}] {props.name} | {vram_gb:.2f} GiB | arch={gcn}")

    # Pick largest-VRAM GPU (avoids accidentally benchmarking an AMD iGPU)
    best_idx = max(range(count), key=lambda i: torch.cuda.get_device_properties(i).total_memory)
    device = torch.device(f"cuda:{best_idx}")
    props = torch.cuda.get_device_properties(best_idx)
    print(f"\nBenchmarking matmul & SDPA on cuda:{best_idx} ({props.name})...")

    # BF16 matmul check (matches Gemma 4 hidden_size=3840)
    a = torch.randn(1024, 3840, device=device, dtype=torch.bfloat16)
    b = torch.randn(3840, 3840, device=device, dtype=torch.bfloat16)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(10):
        c = a @ b
    torch.cuda.synchronize(device)
    dt_ms = (time.perf_counter() - t0) * 100.0
    print(f"  BF16 matmul (1024x3840 @ 3840x3840): OK ({dt_ms:.2f} ms/iter, norm={c.float().norm().item():.1f})")

    # Causal SDPA check
    q = torch.randn(1, 16, 128, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 16, 128, 128, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, 16, 128, 128, device=device, dtype=torch.bfloat16)
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.cuda.synchronize(device)
    print(f"  BF16 causal SDPA (1x16x128x128)   : OK (shape={tuple(out.shape)})")


def check_packages() -> None:
    print("\nChecking core ML packages...")
    import transformers

    print(f"  transformers : {transformers.__version__}")
    has_gemma4_unified = hasattr(transformers, "Gemma4UnifiedForConditionalGeneration") or (
        "gemma4_unified" in transformers.MODEL_MAPPING_NAMES
        if hasattr(transformers, "MODEL_MAPPING_NAMES")
        else False
    )
    print(f"  gemma4_unified registered: {has_gemma4_unified}")

    for pkg in ("peft", "accelerate", "torchaudio", "soundfile", "librosa", "qwen_tts"):
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "installed")
            print(f"  {pkg:13s}: {ver}")
        except Exception as e:
            print(f"  {pkg:13s}: [MISSING/ERR] {e}")

    # Test bitsandbytes ROCm NF4 QLoRA (4-bit base + BF16 LoRA adapter forward & backward)
    try:
        import bitsandbytes as bnb
        import torch

        best_idx = max(
            range(torch.cuda.device_count()),
            key=lambda i: torch.cuda.get_device_properties(i).total_memory,
        )
        device = torch.device(f"cuda:{best_idx}")
        base = bnb.nn.Linear4bit(
            3840, 3840, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4"
        ).to(device)
        lora_a = torch.nn.Linear(3840, 16, bias=False, dtype=torch.bfloat16, device=device)
        lora_b = torch.nn.Linear(16, 3840, bias=False, dtype=torch.bfloat16, device=device)
        x = torch.randn(2, 16, 3840, device=device, dtype=torch.bfloat16)
        y = base(x) + lora_b(lora_a(x))
        loss = y.float().pow(2).mean()
        loss.backward()
        torch.cuda.synchronize(device)
        grad_ok = lora_a.weight.grad is not None and lora_b.weight.grad is not None
        print(f"  bitsandbytes : {bnb.__version__} (NF4 3840x3840 QLoRA fwd+bwd OK, grad={grad_ok})")
    except Exception as e:
        print(f"  bitsandbytes : [WARN] 4-bit GPU test failed: {e}")


if __name__ == "__main__":
    check_torch()
    check_packages()
