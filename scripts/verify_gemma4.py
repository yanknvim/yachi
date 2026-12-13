#!/usr/bin/env python3
"""Stage 0 verification for google/gemma-4-12B-it (NF4 4-bit) on RX 9070 XT.

Checks:
1. Shard-by-shard NF4 4-bit load into 16 GB VRAM (and host RAM footprint).
2. Audio comprehension on Japanese speech (outputs/stage0_qwen3_tts.wav @ 16 kHz):
   - Default processor mask (mm_token_type_ids provided)
   - Strictly causal audio mask (mm_token_type_ids=None)
3. Single 80 ms Full-Duplex tick latency:
   - 2 raw audio frames (40 ms x 2) prefill into KV cache + 1 text token decode.
"""

from __future__ import annotations

import pathlib
import time

import librosa
import numpy as np
import torch
from transformers import (
    AutoModelForMultimodalLM,
    AutoProcessor,
    BitsAndBytesConfig,
    DynamicCache,
)

from yachi.compat import enable_low_vram_bnb_loading

MODEL_ID = "google/gemma-4-12B-it"
IN_WAV = pathlib.Path("outputs/stage0_qwen3_tts.wav")


def load_audio_16k(path: pathlib.Path) -> np.ndarray:
    if path.exists():
        wav, _ = librosa.load(path, sr=16000, mono=True)
        return wav.astype(np.float32)
    print(f"[WARN] {path} not found; falling back to 1.6s synthetic 440Hz tone.")
    t = np.linspace(0, 1.6, 16000 * 16 // 10, dtype=np.float32)
    return 0.1 * np.sin(2.0 * np.pi * 440.0 * t)


def run_audio_eval(model, processor, wav: np.ndarray, *, strictly_causal: bool) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": wav},
                {"type": "text", "text": "この音声の内容を日本語でそのまま文字起こししてください。"},
            ],
        }
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=prompt, audio=[wav], return_tensors="pt")

    if strictly_causal and "mm_token_type_ids" in inputs:
        inputs.pop("mm_token_type_ids")
    elif "mm_token_type_ids" in inputs:
        mm_vals = inputs["mm_token_type_ids"].unique().tolist()
        audio_pos = inputs["input_ids"] == model.config.audio_token_id
        audio_mm_vals = inputs["mm_token_type_ids"][audio_pos].unique().tolist()
        print(f"  [Info] Default mm_token_type_ids unique={mm_vals}, on audio tokens={audio_mm_vals}")

    inputs = {
        k: v.to(model.device, dtype=torch.bfloat16) if v.is_floating_point() else v.to(model.device)
        for k, v in inputs.items()
    }

    with torch.inference_mode():
        t0 = time.perf_counter()
        out_ids = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
        )
        torch.cuda.synchronize(model.device)
        dt = time.perf_counter() - t0

    gen_ids = out_ids[0, inputs["input_ids"].shape[1] :]
    text = processor.decode(gen_ids, skip_special_tokens=True).strip()
    mode = "STRICTLY CAUSAL (mm_token_type_ids=None)" if strictly_causal else "DEFAULT"
    print(f"  [{mode}] ({dt:.2f}s, {len(gen_ids)} tok): {text}")
    return text


def bench_80ms_tick(model, n_ticks: int = 20) -> None:
    """Measure incremental 80ms tick latency: 2 audio frames (40ms x 2) + 1 decode token."""
    device = model.device
    audio_token_id = model.config.audio_token_id
    pad_or_sil_id = model.config.eos_token_id
    if isinstance(pad_or_sil_id, list):
        pad_or_sil_id = pad_or_sil_id[0]

    cache = DynamicCache()
    # Initial 8-token text prompt warmup into KV cache
    init_ids = torch.full((1, 8), pad_or_sil_id, device=device, dtype=torch.long)
    with torch.inference_mode():
        _ = model(input_ids=init_ids, past_key_values=cache, use_cache=True)
        torch.cuda.synchronize(device)

    dummy_2frames = torch.randn(1, 2, 640, device=device, dtype=torch.bfloat16)
    dummy_mask = torch.ones(1, 2, device=device, dtype=torch.bool)
    audio_ids = torch.full((1, 2), audio_token_id, device=device, dtype=torch.long)
    next_tok_ids = torch.full((1, 1), pad_or_sil_id, device=device, dtype=torch.long)

    tick_ms_list: list[float] = []
    with torch.inference_mode():
        for i in range(n_ticks + 3):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            # 1) Ingest 2 raw audio frames (80 ms) strictly causally
            out_a = model(
                input_ids=audio_ids,
                input_features=dummy_2frames,
                input_features_mask=dummy_mask,
                past_key_values=cache,
                use_cache=True,
            )
            cache = out_a.past_key_values
            # 2) Decode 1 control/text token step
            out_t = model(
                input_ids=next_tok_ids,
                past_key_values=cache,
                use_cache=True,
            )
            cache = out_t.past_key_values
            torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if i >= 3:  # discard first 3 warmup ticks
                tick_ms_list.append(dt_ms)

    arr = np.array(tick_ms_list)
    print(
        f"\n80ms Tick Benchmark ({n_ticks} ticks, 2 audio frames + 1 text step, NF4 4-bit):"
        f"\n  mean={arr.mean():.1f} ms | median={np.median(arr):.1f} ms | "
        f"p95={np.percentile(arr, 95):.1f} ms | budget=80.0 ms"
    )


def main() -> None:
    enable_low_vram_bnb_loading()
    device = "cuda:0"
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats(0)

    print(f"Loading {MODEL_ID} in NF4 4-bit on {device}...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForMultimodalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
    )
    model.eval()
    torch.cuda.synchronize(device)
    load_s = time.perf_counter() - t0

    alloc_gb = torch.cuda.memory_allocated(device) / (1024**3)
    resv_gb = torch.cuda.memory_reserved(device) / (1024**3)
    text_cfg = model.config.get_text_config()
    print(f"Loaded in {load_s:.1f}s | VRAM allocated={alloc_gb:.2f} GiB, reserved={resv_gb:.2f} GiB")
    print(
        f"Text config: hidden_size={text_cfg.hidden_size}, layers={text_cfg.num_hidden_layers}, "
        f"use_bidirectional_attention={getattr(text_cfg, 'use_bidirectional_attention', None)}"
    )

    wav = load_audio_16k(IN_WAV)
    print(f"\nEvaluating Japanese audio comprehension ({len(wav)/16000:.2f}s @ 16kHz)...")
    run_audio_eval(model, processor, wav, strictly_causal=False)
    run_audio_eval(model, processor, wav, strictly_causal=True)

    bench_80ms_tick(model, n_ticks=20)

    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    print(f"\nPeak VRAM: {peak_gb:.2f} GiB")


if __name__ == "__main__":
    main()
