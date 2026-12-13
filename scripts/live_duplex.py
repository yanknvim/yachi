#!/usr/bin/env python3
"""Full-Duplex CLI for Yachi-12B: supports both WAV-to-WAV simulation and live mic/speaker mode.

Examples:
  # File-to-file 80ms Full-Duplex simulation (saves assistant 24kHz WAV + stereo L=user/R=assistant)
  uv run python scripts/live_duplex.py \
      --wav-in data/synth_ja/wavs/val_0000_turn_taking.wav \
      --wav-out outputs/duplex_reply.wav \
      --lora-checkpoint checkpoints/yachi_stage1_qlora/final

  # Live microphone / speaker real-time 80ms Full-Duplex session (use headphones to avoid echo)
  uv run python scripts/live_duplex.py --live --lora-checkpoint checkpoints/yachi_stage1_qlora/final
"""

from __future__ import annotations

import argparse
import pathlib
import queue
import sys

import librosa
import numpy as np
import soundfile as sf

from yachi.duplex import SAMPLE_RATE, SAMPLES_PER_TICK
from yachi.engine import DEFAULT_CHAT_SYSTEM_PROMPT, YachiDuplexEngine
from yachi.talker import SAMPLES_PER_FRAME_24K, TTS_SAMPLE_RATE


def run_wav_mode(
    engine: YachiDuplexEngine,
    wav_in: pathlib.Path,
    wav_out: pathlib.Path,
    *,
    temperature: float = 0.75,
    top_p: float = 0.9,
    repetition_penalty: float = 1.2,
) -> None:
    wav, sr = sf.read(wav_in, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != SAMPLE_RATE:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)

    n_ticks = max(1, int(np.ceil(len(wav) / SAMPLES_PER_TICK)))
    padded = np.pad(wav, (0, n_ticks * SAMPLES_PER_TICK - len(wav)))

    out_chunks: list[np.ndarray] = []
    thinker_ms_all: list[float] = []
    talker_ms_all: list[float] = []
    tick_ms_all: list[float] = []

    print(f"Simulating {n_ticks} ticks ({n_ticks * 0.08:.2f}s, pipeline={engine.pipeline}) from {wav_in}...")
    for t in range(n_ticks):
        chunk_in = padded[t * SAMPLES_PER_TICK : (t + 1) * SAMPLES_PER_TICK]
        res = engine.step_tick(
            chunk_in,
            decode_audio=True,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            do_sample=(temperature > 0.0),
        )
        out_chunks.append(res.audio_out_24k)
        thinker_ms_all.append(res.thinker_ms)
        talker_ms_all.append(res.talker_ms)
        tick_ms_all.append(res.tick_ms)
        if res.emitted_label != "<SIL>":
            print(
                f"  [{t * 80:5d}ms] state={res.state.value:11s} tok={res.emitted_label!r:10s} "
                f"(think={res.thinker_ms:.1f}ms, talk={res.talker_ms:.1f}ms, tick={res.tick_ms:.1f}ms)"
            )

    tail = engine.flush_pending_audio()
    if tail is not None:
        out_chunks.append(tail)

    assistant_24k = np.concatenate(out_chunks, axis=0)
    wav_out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(wav_out, assistant_24k, TTS_SAMPLE_RATE)

    # Also write stereo L=user / R=assistant at 24 kHz for easy full-duplex listening
    user_24k = librosa.resample(padded, orig_sr=SAMPLE_RATE, target_sr=TTS_SAMPLE_RATE)
    min_len = min(len(user_24k), len(assistant_24k))
    stereo = np.stack([user_24k[:min_len], assistant_24k[:min_len]], axis=-1)
    stereo_path = wav_out.with_name(wav_out.stem + "_stereo.wav")
    sf.write(stereo_path, stereo, TTS_SAMPLE_RATE)

    th_arr = np.array(thinker_ms_all)
    ta_arr = np.array(talker_ms_all)
    tot_arr = np.array(tick_ms_all)
    active_mask = ta_arr > 5.0
    print(f"\nSaved assistant audio : {wav_out} ({len(assistant_24k)/TTS_SAMPLE_RATE:.2f}s @ 24kHz)")
    print(f"Saved stereo (L/R)    : {stereo_path}")
    print(
        f"All ticks ({len(tot_arr):3d})       : thinker={th_arr.mean():.1f} ms | "
        f"talker={ta_arr.mean():.1f} ms | wall mean={tot_arr.mean():.1f} ms (p95={np.percentile(tot_arr, 95):.1f} ms)"
    )
    if active_mask.any():
        act_tot = tot_arr[active_mask]
        print(
            f"Speaking ticks ({int(active_mask.sum()):3d})  : thinker={th_arr[active_mask].mean():.1f} ms | "
            f"talker={ta_arr[active_mask].mean():.1f} ms | "
            f"wall mean={act_tot.mean():.1f} ms (p95={np.percentile(act_tot, 95):.1f} ms)"
        )


def run_live_mode(
    engine: YachiDuplexEngine,
    *,
    temperature: float = 0.75,
    top_p: float = 0.9,
    repetition_penalty: float = 1.2,
    input_device: int | str | None = None,
    output_device: int | str | None = None,
    mic_gain: float = 1.0,
    record_out: pathlib.Path | None = None,
) -> None:
    import sounddevice as sd

    in_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=4)
    out_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=8)
    # Pre-seed 1 silent 80 ms frame as jitter cushion so OutputStream phase never underruns
    out_q.put_nowait(np.zeros(SAMPLES_PER_FRAME_24K, dtype=np.float32))

    stats = {"in_drops": 0, "out_underruns": 0}
    rec_in: list[np.ndarray] = []
    rec_out: list[np.ndarray] = []
    tick_ms_all: list[float] = []
    talker_ms_all: list[float] = []

    def _in_cb(indata, frames, _time_info, status):
        if status:
            print(f"\n[mic] {status}", file=sys.stderr)
        chunk = indata[:, 0].copy()
        if in_q.full():
            try:
                in_q.get_nowait()
                stats["in_drops"] += 1
            except queue.Empty:
                pass
        try:
            in_q.put_nowait(chunk)
        except queue.Full:
            pass

    def _out_cb(outdata, frames, _time_info, status):
        if status:
            print(f"\n[spk] {status}", file=sys.stderr)
        try:
            chunk = out_q.get_nowait()
            outdata[:, 0] = chunk[:frames]
        except queue.Empty:
            stats["out_underruns"] += 1
            outdata.fill(0)

    print(
        f"Starting live 80 ms Full-Duplex session (pipeline={engine.pipeline}, "
        "Ctrl+C to exit; headphones recommended)..."
    )
    print("Ready! Speak into your microphone.")
    with (
        sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            blocksize=SAMPLES_PER_TICK,
            dtype="float32",
            device=input_device,
            callback=_in_cb,
        ),
        sd.OutputStream(
            samplerate=TTS_SAMPLE_RATE,
            channels=1,
            blocksize=SAMPLES_PER_FRAME_24K,
            dtype="float32",
            device=output_device,
            callback=_out_cb,
        ),
    ):
        try:
            while True:
                user_chunk = in_q.get()
                if mic_gain != 1.0:
                    user_chunk = np.clip(user_chunk * mic_gain, -1.0, 1.0)
                res = engine.step_tick(
                    user_chunk,
                    decode_audio=True,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    do_sample=(temperature > 0.0),
                )
                if out_q.full():
                    try:
                        out_q.get_nowait()
                    except queue.Empty:
                        pass
                out_q.put_nowait(res.audio_out_24k)
                tick_ms_all.append(res.tick_ms)
                talker_ms_all.append(res.talker_ms)
                if record_out is not None:
                    rec_in.append(user_chunk)
                    rec_out.append(res.audio_out_24k)
                if res.emitted_label != "<SIL>":
                    if res.emitted_label.startswith("<SPEAK>") or res.emitted_label.startswith("<BC>"):
                        sys.stdout.write(f"\n[{res.tick_index * 0.08:5.1f}s] {res.emitted_label}")
                    elif res.emitted_label.endswith("<STOP>"):
                        prefix = res.emitted_label[: -len("<STOP>")]
                        sys.stdout.write(f"{prefix} <STOP>\n" if prefix else " <STOP>\n")
                    else:
                        sys.stdout.write(res.emitted_label)
                    sys.stdout.flush()
        except KeyboardInterrupt:
            print("\nSession ended.")

    if tick_ms_all:
        tot_arr = np.array(tick_ms_all)
        ta_arr = np.array(talker_ms_all)
        active = ta_arr > 5.0
        print(
            f"Live stats ({len(tot_arr)} ticks, {len(tot_arr) * 0.08:.1f}s): "
            f"wall mean={tot_arr.mean():.1f} ms (p95={np.percentile(tot_arr, 95):.1f} ms) | "
            f"in_drops={stats['in_drops']} | out_underruns={stats['out_underruns']}"
        )
        if active.any():
            act = tot_arr[active]
            print(
                f"Speaking ticks ({int(active.sum())}): "
                f"wall mean={act.mean():.1f} ms (p95={np.percentile(act, 95):.1f} ms)"
            )
    if record_out is not None and rec_in and rec_out:
        user_24k = librosa.resample(np.concatenate(rec_in), orig_sr=SAMPLE_RATE, target_sr=TTS_SAMPLE_RATE)
        ai_24k = np.concatenate(rec_out)
        n = min(len(user_24k), len(ai_24k))
        stereo = np.stack([user_24k[:n], ai_24k[:n]], axis=-1)
        record_out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(record_out, stereo, TTS_SAMPLE_RATE)
        print(f"Saved live stereo recording (L=mic, R=AI): {record_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Yachi-12B Full-Duplex CLI (WAV or Live Mic)")
    parser.add_argument("--thinker-model", type=str, default="cache/gemma-4-12B-it-nf4")
    parser.add_argument("--lora-checkpoint", type=pathlib.Path, default=None)
    parser.add_argument("--merge-lora", action="store_true")
    parser.add_argument("--projector-path", type=pathlib.Path, default=None)
    parser.add_argument("--speaker", type=str, default="ono_anna")
    parser.add_argument("--language", type=str, default="japanese")
    parser.add_argument("--wav-in", type=pathlib.Path, default=None)
    parser.add_argument("--wav-out", type=pathlib.Path, default=pathlib.Path("outputs/duplex_reply.wav"))
    parser.add_argument("--temperature", type=float, default=0.75, help="Thinker sampling temperature (0 = greedy)")
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.2, help="Repetition penalty on text tokens only")
    parser.add_argument("--live", action="store_true", help="Run real-time mic/speaker session")
    parser.add_argument("--list-devices", action="store_true", help="List audio input/output devices and exit")
    parser.add_argument("--input-device", type=str, default=None, help="Input device index or name for --live")
    parser.add_argument("--output-device", type=str, default=None, help="Output device index or name for --live")
    parser.add_argument("--mic-gain", type=float, default=1.0, help="Software gain multiplier on mic input")
    parser.add_argument(
        "--record-out",
        type=pathlib.Path,
        default=None,
        help="Optional path to save live stereo recording (L=mic, R=AI) at 24 kHz",
    )
    parser.add_argument("--no-pipeline", action="store_true", help="Disable 1-tick Thinker/Talker dual-stream pipelining")
    parser.add_argument("--pure-lora", action="store_true", help="Disable dual-mode Base Gemma 4 reply generation")
    parser.add_argument("--vad-threshold", type=float, default=0.012, help="Mic RMS threshold for user speech detection")
    parser.add_argument("--barge-in-threshold", type=float, default=0.018, help="Mic RMS threshold for barge-in cutoff")
    parser.add_argument("--barge-in-ticks", type=int, default=2, help="Consecutive active 80ms ticks to trigger barge-in (default 2 = 160ms)")
    parser.add_argument("--silence-ticks", type=int, default=5, help="Post-speech silence ticks before triggering reply (default 5 = 400ms)")
    parser.add_argument("--max-turn-tokens", type=int, default=40, help="Max reply tokens per turn (default 40)")
    parser.add_argument("--chat-system-prompt", type=str, default=DEFAULT_CHAT_SYSTEM_PROMPT, help="System prompt for dual-mode reply generation")
    parser.add_argument("--no-lead-skip", action="store_true", help="Disable Talker leading-silence fast-forward")
    args = parser.parse_args()

    if args.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        print("default (in, out):", sd.default.device)
        return

    if not args.live and args.wav_in is None:
        parser.error("Specify either --wav-in <path> or --live")

    def _parse_dev(val: str | None) -> int | str | None:
        if val is None:
            return None
        return int(val) if val.isdigit() else val

    engine = YachiDuplexEngine(
        thinker_model_id=args.thinker_model,
        lora_checkpoint=args.lora_checkpoint,
        merge_lora=args.merge_lora,
        projector_path=args.projector_path,
        speaker=args.speaker,
        language=args.language,
        chat_system_prompt=args.chat_system_prompt,
        pipeline=not args.no_pipeline,
        dual_mode_chat=not args.pure_lora,
        max_turn_tokens=args.max_turn_tokens,
        vad_threshold=args.vad_threshold,
        barge_in_threshold=args.barge_in_threshold,
        barge_in_ticks=args.barge_in_ticks,
        post_speech_silence_ticks=args.silence_ticks,
        fast_forward_lead_silence=not args.no_lead_skip,
    )

    try:
        if args.live:
            run_live_mode(
                engine,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                input_device=_parse_dev(args.input_device),
                output_device=_parse_dev(args.output_device),
                mic_gain=args.mic_gain,
                record_out=args.record_out,
            )
        else:
            run_wav_mode(
                engine,
                args.wav_in,
                args.wav_out,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
            )
    finally:
        engine.close()


if __name__ == "__main__":
    main()
