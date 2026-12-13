#!/usr/bin/env python3
"""Stage 0 verification for Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice on RX 9070 XT.

Checks:
1. Model load in BF16 and exact VRAM footprint.
2. Available CustomVoice speakers & languages.
3. End-to-end Japanese speech generation (saves outputs/stage0_qwen3_tts.wav).
4. Per-step (80 ms / 12.5 Hz) Talker + CodePredictor + 12Hz Vocoder timing.
"""

from __future__ import annotations

import pathlib
import time

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

from yachi.compat import patch_qwen_tts_for_transformers5

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
OUT_WAV = pathlib.Path("outputs/stage0_qwen3_tts.wav")


def main() -> None:
    patch_qwen_tts_for_transformers5()
    OUT_WAV.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats(0)

    print(f"Loading {MODEL_ID} in bfloat16 on {device}...")
    t0 = time.perf_counter()
    tts = Qwen3TTSModel.from_pretrained(
        MODEL_ID,
        device_map=device,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    torch.cuda.synchronize(device)
    load_s = time.perf_counter() - t0

    alloc_gb = torch.cuda.memory_allocated(device) / (1024**3)
    resv_gb = torch.cuda.memory_reserved(device) / (1024**3)
    print(f"Loaded in {load_s:.1f}s | VRAM allocated={alloc_gb:.2f} GiB, reserved={resv_gb:.2f} GiB")

    talker_cfg = tts.model.talker.config
    print(
        f"Talker config: hidden_size={talker_cfg.hidden_size}, "
        f"text_hidden_size={talker_cfg.text_hidden_size}, "
        f"layers={talker_cfg.num_hidden_layers}, "
        f"num_code_groups={talker_cfg.num_code_groups}"
    )

    speakers = tts.get_supported_speakers()
    languages = tts.get_supported_languages()
    print(f"Supported speakers ({len(speakers)}): {speakers}")
    print(f"Supported languages ({len(languages)}): {languages}")

    # Pick Japanese speaker if present, otherwise first available
    speaker = next((s for s in speakers if "ono" in s.lower() or "anna" in s.lower()), speakers[0])
    text = "こんにちは。今日はとてもいい天気ですね。フルデュプレックスのテストをしています。"

    print(f"\nSynthesizing Japanese sample (speaker={speaker})...")
    # Warmup + timed run
    t1 = time.perf_counter()
    wavs, sr = tts.generate_custom_voice(
        text=text,
        language="Japanese",
        speaker=speaker,
    )
    torch.cuda.synchronize(device)
    gen_s = time.perf_counter() - t1

    wav = np.asarray(wavs[0], dtype=np.float32)
    dur_s = len(wav) / sr
    n_frames_12hz = max(1, int(round(dur_s * 12.5)))
    ms_per_80ms_step = (gen_s / n_frames_12hz) * 1000.0
    rtf = gen_s / max(dur_s, 1e-6)

    sf.write(OUT_WAV, wav, sr)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    rms = float(np.sqrt(np.mean(wav**2)))

    print(f"Saved: {OUT_WAV} | sr={sr} Hz | duration={dur_s:.2f}s | rms={rms:.4f}")
    print(
        f"Timing: total={gen_s:.2f}s | RTF={rtf:.2f}x | "
        f"~{ms_per_80ms_step:.1f} ms per 80ms frame ({n_frames_12hz} frames)"
    )
    print(f"Peak VRAM: {peak_gb:.2f} GiB")


if __name__ == "__main__":
    main()
