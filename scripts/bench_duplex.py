#!/usr/bin/env python3
"""Benchmark FastQwen3Talker (1-step 12.5 Hz) and co-resident Yachi-12B on RX 9070 XT.

Tests:
  A. FastQwen3Talker standalone:
     - Streaming 1-step Dual-Track synthesis of a 3-sentence Japanese utterance
     - Saves outputs/stage2_fast_talker.wav and measures per-80ms-frame ms (vs 421.6 ms baseline)
  B. Co-resident RX 9070 XT (16 GB VRAM):
     - Loads Gemma 4 12B (NF4 4-bit) + FastQwen3Talker (BF16) simultaneously
     - Verifies Gemma 4 transcribes FastQwen3Talker's streamed Japanese WAV cleanly
     - Benchmarks 25 simultaneous 80 ms ticks (Gemma 4 1-pass + Talker 1-step + Vocoder + Projector)
"""

from __future__ import annotations

import argparse
import pathlib
import time

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoProcessor

from yachi.engine import YachiDuplexEngine
from yachi.talker import TTS_SAMPLE_RATE, FastQwen3Talker

TEST_TEXT = "こんにちは。今日はとてもいい天気ですね。フルデュプレックスのテストをしています。"
OUT_WAV = pathlib.Path("outputs/stage2_fast_talker.wav")
DEFAULT_NF4_CACHE = pathlib.Path("cache/gemma-4-12B-it-nf4")
DEFAULT_LORA_CKPT = (
    pathlib.Path("checkpoints/yachi_stage1_v2/final")
    if pathlib.Path("checkpoints/yachi_stage1_v2/final").exists()
    else pathlib.Path("checkpoints/yachi_stage1_qlora_ep1/final")
)
DEFAULT_PROJECTOR = pathlib.Path("checkpoints/yachi_stage2_projector/projector")


def bench_fast_talker(talker: FastQwen3Talker, stream: torch.cuda.Stream | None = None) -> pathlib.Path:
    OUT_WAV.parent.mkdir(parents=True, exist_ok=True)
    device = talker.device
    ctx = torch.cuda.stream(stream) if stream is not None else torch.cuda.stream(torch.cuda.current_stream(device))

    with ctx:
        # Warmup 5 steps so ROCm kernels & HIP-Graphs (Talker/CodePredictor/Vocoder) are hot before timing
        talker.reset_turn(speaker="ono_anna", language="japanese")
        warm_ids = talker.tokenizer.encode("はい、了解しました", add_special_tokens=False)
        for wid in warm_ids[:4]:
            talker.step(wid, decode_audio=True)
        talker.step(None, is_eos=True, decode_audio=True)
        if stream is not None:
            stream.synchronize()
        else:
            torch.cuda.synchronize(device)

        # Timed streaming synthesis of full Japanese 3-sentence prompt
        talker.reset_turn(speaker="ono_anna", language="japanese")
        text_ids = talker.tokenizer.encode(TEST_TEXT, add_special_tokens=False)
        chunks: list[np.ndarray] = []
        step_ms: list[float] = []
        max_frames = 150

        for i in range(max_frames):
            tid = text_ids[i] if i < len(text_ids) else None
            is_eos = i >= len(text_ids)
            if stream is not None:
                stream.synchronize()
            else:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            out = talker.step(tid, is_eos=is_eos, decode_audio=True, do_sample=True)
            if stream is not None:
                stream.synchronize()
            else:
                torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if out.finished:
                break
            chunks.append(out.audio_chunk)
            step_ms.append(dt_ms)

    wav = np.concatenate(chunks, axis=0) if chunks else np.zeros(1920, dtype=np.float32)
    sf.write(OUT_WAV, wav, TTS_SAMPLE_RATE)
    dur_s = len(wav) / TTS_SAMPLE_RATE
    rms = float(np.sqrt(np.mean(wav**2)))
    arr = np.array(step_ms)
    rtf = (arr.sum() / 1000.0) / max(dur_s, 1e-6)

    print("\n=== Benchmark A: FastQwen3Talker Standalone (1-step Dual-Track + Causal Vocoder) ===")
    print(f"Saved: {OUT_WAV} | sr={TTS_SAMPLE_RATE} Hz | duration={dur_s:.2f}s ({len(chunks)} frames) | rms={rms:.4f}")
    print(
        f"Per-80ms-frame latency: mean={arr.mean():.1f} ms | median={np.median(arr):.1f} ms | "
        f"p95={np.percentile(arr, 95):.1f} ms | RTF={rtf:.2f}x (baseline HF generate: 421.6 ms)"
    )
    return OUT_WAV


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FastQwen3Talker and co-resident Yachi-12B")
    parser.add_argument("--talker-only", action="store_true", help="Run Benchmark A (FastQwen3Talker) only")
    parser.add_argument(
        "--thinker-model",
        type=str,
        default=str(DEFAULT_NF4_CACHE) if DEFAULT_NF4_CACHE.exists() else "google/gemma-4-12B-it",
        help="Path or HF repo for Gemma 4 12B Thinker (prefers pre-quantized NF4 cache)",
    )
    parser.add_argument(
        "--lora-checkpoint",
        type=str,
        default=str(DEFAULT_LORA_CKPT) if DEFAULT_LORA_CKPT.exists() else "",
        help="Stage 1 QLoRA checkpoint path (pass empty string '' to benchmark base model only)",
    )
    parser.add_argument(
        "--projector-path",
        type=str,
        default=str(DEFAULT_PROJECTOR) if DEFAULT_PROJECTOR.exists() else "",
        help="Stage 2 ResidualHiddenProjector path (pass empty string '' to disable)",
    )
    parser.add_argument(
        "--ticks",
        type=int,
        default=50,
        help="Number of active speaking ticks to benchmark in Benchmark B (excluding warmup)",
    )
    parser.add_argument(
        "--no-pipeline",
        action="store_true",
        help="Disable 1-tick Thinker/Talker dual-stream pipelining (measure sequential mode)",
    )
    args = parser.parse_args()

    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats(0)

    if args.talker_only:
        print("Loading FastQwen3Talker standalone (BF16 on cuda:0)...")
        t0 = time.perf_counter()
        talker = FastQwen3Talker(device="cuda:0", dtype=torch.bfloat16, speaker="ono_anna", language="japanese")
        torch.cuda.synchronize(0)
        print(
            f"Loaded in {time.perf_counter() - t0:.1f}s | "
            f"VRAM alloc={torch.cuda.memory_allocated(0)/1024**3:.2f} GiB"
        )
        bench_fast_talker(talker)
        print(f"Peak VRAM: {torch.cuda.max_memory_allocated(0)/1024**3:.2f} GiB")
        return

    lora_ckpt = args.lora_checkpoint or None
    proj_path = args.projector_path or None
    use_pipeline = not args.no_pipeline
    print(
        f"Loading co-resident YachiDuplexEngine (Thinker={args.thinker_model}, "
        f"LoRA={lora_ckpt}, Projector={proj_path}, pipeline={use_pipeline})..."
    )
    t_load = time.perf_counter()
    engine = YachiDuplexEngine(
        thinker_model_id=args.thinker_model,
        lora_checkpoint=lora_ckpt,
        projector_path=proj_path,
        speaker="ono_anna",
        language="japanese",
        pipeline=use_pipeline,
    )
    torch.cuda.synchronize(0)
    alloc_gb = torch.cuda.memory_allocated(0) / (1024**3)
    resv_gb = torch.cuda.memory_reserved(0) / (1024**3)
    print(
        f"Co-resident load complete in {time.perf_counter() - t_load:.1f}s | "
        f"VRAM allocated={alloc_gb:.2f} GiB, reserved={resv_gb:.2f} GiB"
    )

    # Benchmark A: FastQwen3Talker streaming synthesis & speed
    # Run on engine's Talker worker thread when pipelined so Inductor CUDAGraphTrees TLS stays on one thread
    if engine.pipeline and engine._talker_pool is not None:
        wav_path = engine._talker_pool.submit(bench_fast_talker, engine.talker, engine._talker_stream).result()
    else:
        wav_path = bench_fast_talker(engine.talker, stream=engine._talker_stream)

    # Verify FastQwen3Talker audio intelligibility using base Gemma 4 12B (skipped when Stage 1 Duplex LoRA is loaded)
    if lora_ckpt is None:
        print("\n=== Co-Resident Audio Intelligibility Check (Base Gemma 4 transcribing FastQwen3Talker WAV) ===")
        wav_16k, _ = librosa.load(wav_path, sr=16000, mono=True)
        processor = AutoProcessor.from_pretrained(args.thinker_model)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": wav_16k},
                    {"type": "text", "text": "この音声の内容を日本語でそのまま文字起こししてください。"},
                ],
            }
        ]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=prompt, audio=[wav_16k], return_tensors="pt")
        inputs.pop("mm_token_type_ids", None)  # Strictly causal
        inputs = {
            k: v.to(engine.device, dtype=torch.bfloat16) if v.is_floating_point() else v.to(engine.device)
            for k, v in inputs.items()
        }
        with torch.inference_mode():
            out_ids = engine.thinker.generate(**inputs, max_new_tokens=64, do_sample=False)
        gen_text = processor.decode(out_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        print(f"  Original text      : {TEST_TEXT}")
        print(f"  Gemma 4 transcript : {gen_text}")
    else:
        print("\n=== Audio Intelligibility Check skipped (Stage 1 Duplex LoRA loaded; run with --lora-checkpoint '' for base ASR) ===")

    # Benchmark B: Simultaneous 80ms Full-Duplex tick loop (Thinker 1-pass + Talker 1-step + Projector)
    mode_label = "Pipelined 1-tick Dual-Stream" if engine.pipeline else "Sequential"
    print(f"\n=== Benchmark B: Co-Resident Simultaneous 80 ms Tick Loop ({mode_label}: Active Speaking) ===")
    engine.reset_session()
    qwen_ids = engine.talker.tokenizer.encode(TEST_TEXT * 3, add_special_tokens=False)

    dummy_pcm = np.zeros(1280, dtype=np.float32)
    dummy_h = torch.zeros(1, 1, 3840, device=engine.device, dtype=torch.bfloat16)
    thinker_times: list[float] = []
    talker_times: list[float] = []
    total_times: list[float] = []
    n_warmup = 5
    total_steps = n_warmup + args.ticks

    with torch.inference_mode():
        for i in range(total_steps):
            # Force Talker active on every tick (exactly once) to measure worst-case simultaneous load
            tid = qwen_ids[i % len(qwen_ids)]

            if engine.pipeline:
                if engine.talker._finished:
                    engine._reset_talker_turn()
                if engine._pending_talker_job is None:
                    engine._pending_talker_job = (tid, False, dummy_h, True)
                res = engine.step_tick(dummy_pcm, decode_audio=True)
                th_ms = res.thinker_ms
                ta_ms = res.talker_ms
                tot_ms = res.tick_ms
            else:
                torch.cuda.synchronize(0)
                t0 = time.perf_counter()
                res = engine.step_tick(dummy_pcm, decode_audio=True)
                t1 = time.perf_counter()
                if res.talker_ms > 5.0:
                    th_ms = res.thinker_ms
                    ta_ms = res.talker_ms
                    tot_ms = (t1 - t0) * 1000.0
                else:
                    t_out = engine.talker.step(tid, is_eos=False, gemma_hidden=dummy_h, decode_audio=True)
                    torch.cuda.synchronize(0)
                    t2 = time.perf_counter()
                    if t_out.finished:
                        engine.talker.reset_turn(speaker="ono_anna", language="japanese")
                        continue
                    th_ms = res.thinker_ms
                    ta_ms = (t2 - t1) * 1000.0
                    tot_ms = (t2 - t0) * 1000.0

            if i >= n_warmup:
                thinker_times.append(th_ms)
                talker_times.append(ta_ms)
                total_times.append(tot_ms)

    engine.close()

    th = np.array(thinker_times)
    ta = np.array(talker_times)
    tot = np.array(total_times)
    peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3)
    status = "PASS (< 80 ms)" if (tot.mean() < 80.0 and np.percentile(tot, 95) < 80.0) else "OVER BUDGET (>= 80 ms)"

    print(f"  Measured ticks                          : {len(tot)}")
    print(f"  Thinker (Gemma 4 12B NF4 + FastLoRA)    : mean={th.mean():.1f} ms | p95={np.percentile(th, 95):.1f} ms")
    print(f"  Talker  (Qwen3-TTS 0.6B + 12Hz Vocoder) : mean={ta.mean():.1f} ms | p95={np.percentile(ta, 95):.1f} ms")
    print(
        f"  Effective wall-clock per 80 ms tick     : mean={tot.mean():.1f} ms | "
        f"median={np.median(tot):.1f} ms | p95={np.percentile(tot, 95):.1f} ms (budget=80.0 ms) -> {status}"
    )
    print(f"  Co-resident Peak VRAM                   : {peak_gb:.2f} GiB / 15.92 GiB")


if __name__ == "__main__":
    main()
