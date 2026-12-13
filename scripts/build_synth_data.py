#!/usr/bin/env python3
"""Generate a Japanese 80 ms Full-Duplex synthetic training dataset using Qwen3-TTS.

Covers all 4 core Full-Duplex behaviors:
  1. turn_taking  : User finishes speaking -> pause -> <SPEAK> response <STOP>
  2. silence_hold : User pauses briefly mid-utterance then continues -> hold <SIL>, respond after end
  3. backchannel  : Long user turn -> insert <BC> はい。/なるほど。 <STOP> mid-turn, then respond
  4. barge_in     : Assistant starts speaking -> user interrupts mid-utterance -> immediate <STOP>
                    within 160-240 ms, listen with <SIL>, then answer the interrupting utterance.

Synthesizes a compact bank of user utterances with Qwen3-TTS (cached on disk), then composes
randomized 16 kHz user audio tracks with realistic low-level room noise and exact 80 ms event labels.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch

from yachi.compat import patch_qwen_tts_for_transformers5
from yachi.duplex import SAMPLE_RATE, TICK_MS

TTS_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"

# Japanese dialogue templates covering all 4 Full-Duplex behaviors
TURN_TAKING_BANK = [
    ("こんにちは、今日の東京の天気はどうですか？", "こんにちは。今日は晴れ時々曇りで、過ごしやすい天気ですよ。"),
    ("おすすめのコーヒーの淹れ方を教えて。", "お湯の温度を九十度くらいにして、ゆっくり蒸らすと香りが立ちますよ。"),
    ("明日の朝七時にアラームをセットして。", "はい、明日の朝七時にアラームをセットしました。"),
    ("最近のAIの進化って本当に早いね。", "そうですね、音声対話もかなり自然になってきましたね。"),
]

SILENCE_HOLD_BANK = [
    (
        "えーっと、今週末なんだけど",
        "箱根に日帰り温泉でも行こうかなと思ってるんだ。",
        "いいですね、箱根なら電車でも行きやすいですし、ゆっくりリフレッシュできそうですね。",
    ),
    (
        "昨日の会議で決まった件なんだけど",
        "スケジュールを来週の水曜日に変更したいんだ。",
        "承知しました。来週の水曜日にスケジュールを調整しておきますね。",
    ),
]

BACKCHANNEL_BANK = [
    (
        "昨日すごく面白い映画を見たんだけど、映像も音楽も本当にきれいで、最後の展開にはびっくりしたよ。",
        "へー。",
        "それはいいですね。どんなジャンルの映画だったんですか？",
    ),
    (
        "最近ランニングを始めてね、最初は二キロでもきつかったんだけど、ようやく五キロ走れるようになったんだ。",
        "すごいですね。",
        "継続されていて素晴らしいですね。走るペースも上がってきましたか？",
    ),
]

BARGE_IN_BANK = [
    (
        "日本の歴史について少し教えて。",
        "日本の歴史は縄文時代から始まり、弥生時代に稲作が広まり、古墳時代には大きな古墳が築かれました。",
        "あ、ごめん、戦国時代だけでいいや。",
        "失礼しました。戦国時代は応仁の乱以降、織田信長や豊臣秀吉らが天下統一を目指した時代ですね。",
    ),
    (
        "京都のおすすめ観光スポットをいくつか挙げて。",
        "清水寺や金閣寺、伏見稲荷大社、嵐山の竹林の小径などが定番で、季節ごとに違う景色が楽しめます。",
        "ちょっと待って、静かな穴場がいいな。",
        "なるほど、穴場でしたら大原の三千院や詩仙堂あたりが落ち着いていておすすめです。",
    ),
]

USER_SPEAKERS = ["ryan", "serena", "vivian", "ono_anna"]


def _add_room_noise(wav: np.ndarray, rng: np.random.Generator, snr_std: float = 0.0015) -> np.ndarray:
    noise = rng.normal(0.0, snr_std, size=wav.shape).astype(np.float32)
    return np.clip(wav + noise, -0.98, 0.98)


def _silence(ms: float) -> np.ndarray:
    n = max(0, int(round(ms * SAMPLE_RATE / 1000.0)))
    return np.zeros(n, dtype=np.float32)


def _ensure_clip_bank(
    clip_dir: pathlib.Path,
    speakers: list[str],
    *,
    dry_run_sine: bool = False,
) -> dict[tuple[str, str], np.ndarray]:
    """Synthesize (or load cached) 16 kHz user utterance clips."""
    clip_dir.mkdir(parents=True, exist_ok=True)
    needed_texts: list[str] = []
    for u, _ in TURN_TAKING_BANK:
        needed_texts.append(u)
    for u1, u2, _ in SILENCE_HOLD_BANK:
        needed_texts.extend([u1, u2])
    for u, _, _ in BACKCHANNEL_BANK:
        needed_texts.append(u)
    for u1, _, u2, _ in BARGE_IN_BANK:
        needed_texts.extend([u1, u2])
    unique_texts = list(dict.fromkeys(needed_texts))

    clips: dict[tuple[str, str], np.ndarray] = {}
    missing: list[tuple[str, str, pathlib.Path]] = []
    for idx, text in enumerate(unique_texts):
        spk = speakers[idx % len(speakers)]
        wav_path = clip_dir / f"clip_{idx:03d}_{spk}.wav"
        if wav_path.exists():
            wav, sr = sf.read(wav_path, dtype="float32")
            if sr != SAMPLE_RATE:
                wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)
            clips[(text, spk)] = wav.astype(np.float32)
        else:
            missing.append((text, spk, wav_path))

    if missing and dry_run_sine:
        for text, spk, wav_path in missing:
            dur = max(1.0, len(text) * 0.11)
            t = np.linspace(0, dur, int(dur * SAMPLE_RATE), dtype=np.float32)
            wav = (0.08 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
            sf.write(wav_path, wav, SAMPLE_RATE)
            clips[(text, spk)] = wav
        return clips

    if missing:
        from yachi.talker import FastQwen3Talker

        print(f"Synthesizing {len(missing)} Japanese user audio clips with FastQwen3Talker ({TTS_MODEL_ID})...")
        torch.cuda.set_device(0)
        talker = FastQwen3Talker(
            model_id=TTS_MODEL_ID,
            device="cuda:0",
            dtype=torch.bfloat16,
            compile_code_predictor=True,
        )
        for i, (text, spk, wav_path) in enumerate(missing, 1):
            wav, sr = talker.synthesize_utterance(text=text, language="japanese", speaker=spk)
            if sr != SAMPLE_RATE:
                wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)
            # Trim long trailing silence while keeping natural envelope
            wav, _ = librosa.effects.trim(wav, top_db=32)
            sf.write(wav_path, wav, SAMPLE_RATE)
            clips[(text, spk)] = wav
            print(f"  [{i}/{len(missing)}] {wav_path.name} ({len(wav)/SAMPLE_RATE:.2f}s): {text}")

        del talker
        torch.cuda.empty_cache()

    return clips


def _clip_for(clips: dict[tuple[str, str], np.ndarray], text: str) -> np.ndarray:
    for (t, _), wav in clips.items():
        if t == text:
            return wav
    raise KeyError(text)


def _compose_sample(
    sample_idx: int,
    scenario: str,
    clips: dict[tuple[str, str], np.ndarray],
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    lead_sil = float(rng.choice([240, 320, 400]))
    tail_sil = 480.0

    if scenario == "turn_taking":
        u_text, a_text = TURN_TAKING_BANK[sample_idx % len(TURN_TAKING_BANK)]
        u_wav = _clip_for(clips, u_text)
        u_dur_ms = len(u_wav) * 1000.0 / SAMPLE_RATE
        resp_delay = float(rng.choice([160, 240, 320]))
        a_start = lead_sil + u_dur_ms + resp_delay
        a_dur = max(1200.0, len(a_text) * 110.0)
        total_wav = np.concatenate([_silence(lead_sil), u_wav, _silence(resp_delay + a_dur + tail_sil)])
        events = [{"type": "speak", "start_ms": a_start, "end_ms": a_start + a_dur, "text": a_text}]
        return _add_room_noise(total_wav, rng), events

    if scenario == "silence_hold":
        u1, u2, a_text = SILENCE_HOLD_BANK[sample_idx % len(SILENCE_HOLD_BANK)]
        w1, w2 = _clip_for(clips, u1), _clip_for(clips, u2)
        mid_pause = float(rng.choice([320, 400, 480]))  # brief mid-turn pause: hold <SIL>!
        resp_delay = float(rng.choice([240, 320]))
        u_end = lead_sil + (len(w1) + len(w2)) * 1000.0 / SAMPLE_RATE + mid_pause
        a_start = u_end + resp_delay
        a_dur = max(1400.0, len(a_text) * 110.0)
        total_wav = np.concatenate([
            _silence(lead_sil),
            w1,
            _silence(mid_pause),
            w2,
            _silence(resp_delay + a_dur + tail_sil),
        ])
        events = [{"type": "speak", "start_ms": a_start, "end_ms": a_start + a_dur, "text": a_text}]
        return _add_room_noise(total_wav, rng), events

    if scenario == "backchannel":
        u_text, bc_text, a_text = BACKCHANNEL_BANK[sample_idx % len(BACKCHANNEL_BANK)]
        u_wav = _clip_for(clips, u_text)
        u_dur_ms = len(u_wav) * 1000.0 / SAMPLE_RATE
        bc_start = lead_sil + u_dur_ms * float(rng.uniform(0.45, 0.60))
        bc_start = round(bc_start / TICK_MS) * TICK_MS
        resp_delay = float(rng.choice([240, 320]))
        a_start = lead_sil + u_dur_ms + resp_delay
        a_dur = max(1200.0, len(a_text) * 110.0)
        total_wav = np.concatenate([_silence(lead_sil), u_wav, _silence(resp_delay + a_dur + tail_sil)])
        events = [
            {"type": "bc", "start_ms": bc_start, "text": bc_text, "ms_per_token": 160.0},
            {"type": "speak", "start_ms": a_start, "end_ms": a_start + a_dur, "text": a_text},
        ]
        return _add_room_noise(total_wav, rng), events

    if scenario == "barge_in":
        u1, a_long, u2_int, a_follow = BARGE_IN_BANK[sample_idx % len(BARGE_IN_BANK)]
        w1, w2 = _clip_for(clips, u1), _clip_for(clips, u2_int)
        w1_ms = len(w1) * 1000.0 / SAMPLE_RATE
        w2_ms = len(w2) * 1000.0 / SAMPLE_RATE
        resp_delay = 240.0
        a1_start = lead_sil + w1_ms + resp_delay
        # User barges in 1.0–1.4s after assistant starts speaking
        speak_before_int = float(rng.choice([960, 1120, 1280]))
        u2_start = a1_start + speak_before_int
        # Model reacts and emits <STOP> within 160–240 ms (2–3 ticks) of barge-in onset
        stop_latency = float(rng.choice([160, 240]))
        a1_stop = u2_start + stop_latency
        a2_start = u2_start + w2_ms + 240.0
        a2_dur = max(1400.0, len(a_follow) * 110.0)

        total_wav = np.concatenate([
            _silence(lead_sil),
            w1,
            _silence(resp_delay + speak_before_int),
            w2,
            _silence(240.0 + a2_dur + tail_sil),
        ])
        events = [
            {
                "type": "speak",
                "start_ms": a1_start,
                "end_ms": a1_start + len(a_long) * 110.0,
                "stop_ms": a1_stop,
                "text": a_long,
            },
            {
                "type": "speak",
                "start_ms": a2_start,
                "end_ms": a2_start + a2_dur,
                "text": a_follow,
            },
        ]
        return _add_room_noise(total_wav, rng), events

    raise ValueError(f"Unknown scenario: {scenario}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build synthetic Japanese Full-Duplex dataset")
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("data/synth_ja"))
    parser.add_argument("--num-train", type=int, default=24)
    parser.add_argument("--num-val", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dry-run-sine",
        action="store_true",
        help="Use synthetic sine tones instead of Qwen3-TTS (fast unit testing)",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)

    clip_dir = args.out_dir / "clips"
    wav_dir = args.out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    clips = _ensure_clip_bank(clip_dir, USER_SPEAKERS, dry_run_sine=args.dry_run_sine)

    scenarios = ["turn_taking", "silence_hold", "backchannel", "barge_in"]
    for split, count in [("train", args.num_train), ("val", args.num_val)]:
        manifest_path = args.out_dir / f"{split}.jsonl"
        with manifest_path.open("w", encoding="utf-8") as f:
            for i in range(count):
                scenario = scenarios[i % len(scenarios)]
                wav, events = _compose_sample(i, scenario, clips, rng)
                sample_id = f"{split}_{i:04d}_{scenario}"
                rel_wav = pathlib.Path("wavs") / f"{sample_id}.wav"
                sf.write(args.out_dir / rel_wav, wav, SAMPLE_RATE)
                rec = {
                    "id": sample_id,
                    "scenario": scenario,
                    "user_audio_path": str(rel_wav),
                    "duration_ms": round(len(wav) * 1000.0 / SAMPLE_RATE, 1),
                    "events": events,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Wrote {count} samples to {manifest_path}")


if __name__ == "__main__":
    main()
