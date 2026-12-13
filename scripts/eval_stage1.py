#!/usr/bin/env python3
"""Simulate 80 ms streaming inference with a trained Stage 1 Yachi-12B LoRA checkpoint.

Feeds a validation sample 1 tick (80 ms = 2 audio frames) at a time using a SINGLE
3-token forward pass `[prev_tok, A_{t,0}, A_{t,1}]` per tick and compares the predicted
Full-Duplex timeline against ground truth while measuring live tick latency.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import librosa
import numpy as np
from peft import PeftModel
import soundfile as sf
import torch
from transformers import AutoModelForMultimodalLM, AutoTokenizer, BitsAndBytesConfig, DynamicCache

from yachi.compat import enable_low_vram_bnb_loading
from yachi.duplex import (
    DEFAULT_SYSTEM_PROMPT,
    FRAMES_PER_TICK,
    SAMPLE_RATE,
    DuplexTokens,
    attach_tied_control_logit_hook,
    decode_tick_timeline,
    events_to_tick_tokens,
    waveform_to_frames,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Streaming 80ms tick evaluation for Stage 1 LoRA")
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
    parser.add_argument("--manifest", type=pathlib.Path, default=pathlib.Path("data/synth_ja/val.jsonl"))
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--max-ticks", type=int, default=180)
    args = parser.parse_args()

    meta = json.loads((args.checkpoint / "duplex_meta.json").read_text(encoding="utf-8"))
    model_id = meta["model_id"]

    records = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rec = records[args.index]
    wav_path = pathlib.Path(rec["user_audio_path"])
    if not wav_path.is_absolute():
        wav_path = args.manifest.parent / wav_path

    wav, sr = sf.read(wav_path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != SAMPLE_RATE:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)

    enable_low_vram_bnb_loading()
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    tokens = DuplexTokens.from_tokenizer(tokenizer)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = AutoModelForMultimodalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
    )
    torch.cuda.empty_cache()
    model = PeftModel.from_pretrained(base, args.checkpoint)
    attach_tied_control_logit_hook(model, tokens)
    model.eval()
    torch.cuda.empty_cache()

    frames = waveform_to_frames(wav)
    num_ticks = min(args.max_ticks, frames.shape[0] // FRAMES_PER_TICK)
    frames = frames[: num_ticks * FRAMES_PER_TICK]
    gt_ticks = events_to_tick_tokens(rec["events"], num_ticks, tokenizer, tokens)

    # Prefill system prompt into KV cache
    prompt_ids = []
    if tokenizer.bos_token_id is not None:
        prompt_ids.append(int(tokenizer.bos_token_id))
    prompt_ids.extend(tokenizer.encode(DEFAULT_SYSTEM_PROMPT + "\n", add_special_tokens=False))

    cache = DynamicCache()
    with torch.inference_mode():
        out = model(
            input_ids=torch.tensor([prompt_ids], device=device, dtype=torch.long),
            cache=cache,
            use_cache=True,
        )
        cache = out.past_key_values

        pred_ticks: list[int] = []
        tick_ms: list[float] = []
        prev_tok: int | None = None

        for t in range(num_ticks):
            f_pair = torch.from_numpy(frames[2 * t : 2 * t + 2]).unsqueeze(0).to(device, dtype=torch.bfloat16)
            f_mask = torch.ones(1, 2, device=device, dtype=torch.bool)
            if prev_tok is None:
                step_ids = torch.tensor([[tokens.audio_id, tokens.audio_id]], device=device, dtype=torch.long)
            else:
                step_ids = torch.tensor(
                    [[prev_tok, tokens.audio_id, tokens.audio_id]], device=device, dtype=torch.long
                )

            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            out = model(
                input_ids=step_ids,
                input_features=f_pair,
                input_features_mask=f_mask,
                cache=cache,
                use_cache=True,
            )
            cache = out.past_key_values
            next_tok = int(out.logits[0, -1].argmax().item())
            torch.cuda.synchronize(device)
            dt = (time.perf_counter() - t0) * 1000.0

            pred_ticks.append(next_tok)
            if t >= 3:
                tick_ms.append(dt)
            prev_tok = next_tok

    arr = np.array(tick_ms)
    print(f"Sample: {rec['id']} (scenario={rec.get('scenario')}, ticks={num_ticks})")
    print(f"Single-pass 80ms tick latency: mean={arr.mean():.1f} ms | median={np.median(arr):.1f} ms | p95={np.percentile(arr, 95):.1f} ms")
    print("\n--- Ground Truth ---")
    print(decode_tick_timeline(gt_ticks, tokenizer, tokens))
    print("\n--- Predicted ---")
    print(decode_tick_timeline(pred_ticks, tokenizer, tokens))


if __name__ == "__main__":
    main()
