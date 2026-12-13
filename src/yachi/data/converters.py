"""Converters turning open 2-speaker Japanese corpora into Yachi-12B 80 ms JSONL windows.

Supported sources:
  1. IngCrowd/japanese-themed-dialogue (real human stereo + ELAN .eaf annotations)
  2. MagicHub/Japanese_Spontaneous_Conversation_Training_Dataset (real human 2ch + TXT)
  3. Rakuto/DailyTalkContiguous-ja (stereo 16 kHz + char-level SPEAKER_MAIN JSON)

Each output window (default 14.4s = 180 ticks) saves:
  - `user_audio_path`      : 16 kHz mono WAV (user mic channel)
  - `assistant_audio_path` : 16 kHz mono WAV (assistant reference channel, for Stage 2)
  - `events`               : timestamped `speak` / `bc` events relative to window start (ms)
"""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any
import xml.etree.ElementTree as ET

import librosa
import numpy as np
import soundfile as sf

from yachi.duplex import SAMPLE_RATE

# Common Japanese backchannel prefixes/utterances for automatic <BC> vs <SPEAK> tagging
_BC_PATTERN = re.compile(
    r"^(うん+|はい+|ええ+|あー+|おー+|へー+|ふーん+|そう(だよね|だね|ですね|なの|か)?|"
    r"なるほど|わかる|わかります|たしかに|ほんと(に)?|まじ(で)?|えっ?|おお|はーい|いやー)[。、！？!?.]*$"
)

# MagicHub non-speech / calibration filter tags
_MAGICHUB_SKIP_SUBSTR = ("マジックデータ", "レコーダー", "ザトピックイズ", "[PII]", "[SYSTEM]", "[MUSIC]")
_BRACKET_TAGS_RE = re.compile(r"\[(?:LAUGHTER|SONANT|NPS|\+|\*)\]|<[^>]+>")


def load_mono_16k(path: pathlib.Path, channel: int | None = None) -> np.ndarray:
    """Load WAV as float32 mono @ 16 kHz (optionally selecting stereo channel 0 or 1)."""
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        if channel is not None:
            wav = wav[:, channel]
        else:
            wav = wav.mean(axis=-1)
    if sr != SAMPLE_RATE:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)
    return np.asarray(wav, dtype=np.float32)


def clean_japanese_text(text: str) -> str:
    """Strip corpus markup tags and extra whitespace while preserving spoken Japanese."""
    text = _BRACKET_TAGS_RE.sub("", text)
    text = re.sub(r"\s+", "", text).strip()
    return text


def classify_event_type(
    text: str,
    start_ms: float,
    end_ms: float,
    user_segments: list[tuple[float, float]] | None = None,
) -> str:
    """Tag short overlapping/reactive utterances as backchannels (`bc`), others as `speak`."""
    dur_ms = max(0.0, end_ms - start_ms)
    cleaned = text.strip()
    if dur_ms <= 1400.0 and len(cleaned) <= 10 and _BC_PATTERN.match(cleaned):
        return "bc"
    if user_segments and dur_ms <= 1100.0 and len(cleaned) <= 8:
        # Check if this short utterance overlaps with an active user segment
        for u_s, u_e in user_segments:
            if u_s <= start_ms <= u_e or u_s <= end_ms <= u_e:
                return "bc"
    return "speak"


def slice_conversation_into_windows(
    *,
    conv_id: str,
    source: str,
    user_wav: np.ndarray,
    asst_wav: np.ndarray,
    asst_events: list[dict[str, Any]],
    out_wav_dir: pathlib.Path,
    window_ms: float = 14_400.0,
    stride_ms: float = 12_000.0,
    min_window_ms: float = 3_200.0,
) -> list[dict[str, Any]]:
    """Slice a long 2-channel conversation into overlapping 14.4s (180-tick) Yachi windows."""
    n_samples = min(len(user_wav), len(asst_wav))
    total_ms = n_samples * 1000.0 / SAMPLE_RATE
    if total_ms < min_window_ms or not asst_events:
        return []

    records: list[dict[str, Any]] = []
    win_start = 0.0
    win_idx = 0

    while win_start < total_ms - min_window_ms:
        win_end = min(total_ms, win_start + window_ms)
        # Collect assistant events that start after >= 240 ms (avoid unprompted t=0 fragments)
        # and leave at least 400 ms before window end
        local_events: list[dict[str, Any]] = []
        for ev in asst_events:
            s_ms = float(ev["start_ms"])
            e_ms = float(ev["end_ms"])
            rel_s = s_ms - win_start
            if rel_s >= 240.0 and s_ms <= win_end - 400.0:
                rel_e = min(win_end - win_start, max(rel_s + 160.0, e_ms - win_start))
                ev_copy = {
                    "type": ev["type"],
                    "start_ms": round(rel_s, 1),
                    "end_ms": round(rel_e, 1),
                    "text": ev["text"],
                }
                if ev.get("stop_ms") is not None and float(ev["stop_ms"]) < win_end:
                    ev_copy["stop_ms"] = round(float(ev["stop_ms"]) - win_start, 1)
                local_events.append(ev_copy)

        if local_events:
            s_idx = int(round(win_start * SAMPLE_RATE / 1000.0))
            e_idx = int(round(win_end * SAMPLE_RATE / 1000.0))
            u_slice = user_wav[s_idx:e_idx]
            a_slice = asst_wav[s_idx:e_idx]

            # Skip windows where user channel is completely silent and assistant has only 1 fragment
            u_rms = float(np.sqrt(np.mean(u_slice**2))) if len(u_slice) else 0.0
            a_rms = float(np.sqrt(np.mean(a_slice**2))) if len(a_slice) else 0.0
            if a_rms > 1e-4 and (u_rms > 1e-4 or len(local_events) >= 1):
                sample_id = f"{conv_id}_w{win_idx:03d}"
                u_rel = pathlib.Path("wavs") / source / f"{sample_id}_user.wav"
                a_rel = pathlib.Path("wavs") / source / f"{sample_id}_asst.wav"
                (out_wav_dir / source).mkdir(parents=True, exist_ok=True)
                sf.write(out_wav_dir.parent / u_rel, u_slice, SAMPLE_RATE)
                sf.write(out_wav_dir.parent / a_rel, a_slice, SAMPLE_RATE)

                has_bc = any(ev["type"] == "bc" for ev in local_events)
                records.append(
                    {
                        "id": sample_id,
                        "conv_id": conv_id,
                        "source": source,
                        "scenario": "real_backchannel" if has_bc else "real_dialogue",
                        "user_audio_path": str(u_rel),
                        "assistant_audio_path": str(a_rel),
                        "duration_ms": round((e_idx - s_idx) * 1000.0 / SAMPLE_RATE, 1),
                        "events": local_events,
                    }
                )
                win_idx += 1

        if win_end >= total_ms:
            break
        win_start += stride_ms

    return records


def convert_ingcrowd_dir(raw_dir: pathlib.Path, out_root: pathlib.Path) -> list[dict[str, Any]]:
    """Convert `IngCrowd/japanese-themed-dialogue` (both speaker directions per session)."""
    out_wav_dir = out_root / "wavs"
    all_records: list[dict[str, Any]] = []

    for eaf_path in sorted(raw_dir.rglob("*.eaf")):
        session_dir = eaf_path.parent
        stem = eaf_path.stem
        wav1_p = session_dir / f"{stem}_individual_audio1.wav"
        wav2_p = session_dir / f"{stem}_individual_audio2.wav"
        if not wav1_p.exists() or not wav2_p.exists():
            continue

        root = ET.fromstring(eaf_path.read_text(encoding="utf-8"))
        slots = {ts.attrib["TIME_SLOT_ID"]: int(ts.attrib["TIME_VALUE"]) for ts in root.findall(".//TIME_SLOT")}

        tiers: dict[str, list[tuple[float, float, str]]] = {}
        for tier in root.findall(".//TIER"):
            tid = tier.attrib.get("TIER_ID", "")
            segs: list[tuple[float, float, str]] = []
            for ann in tier.findall(".//ALIGNABLE_ANNOTATION"):
                t1 = float(slots[ann.attrib["TIME_SLOT_REF1"]])
                t2 = float(slots[ann.attrib["TIME_SLOT_REF2"]])
                val_el = ann.find("ANNOTATION_VALUE")
                txt = clean_japanese_text(val_el.text or "") if val_el is not None else ""
                if txt and t2 > t1:
                    segs.append((t1, t2, txt))
            tiers[tid] = sorted(segs, key=lambda x: x[0])

        s1_segs = tiers.get("speaker_1", [])
        s2_segs = tiers.get("speaker_2", [])
        if not s1_segs or not s2_segs:
            continue

        wav1 = load_mono_16k(wav1_p)
        wav2 = load_mono_16k(wav2_p)

        # Create both directions: (user=spk1, asst=spk2) and (user=spk2, asst=spk1)
        for tag, u_wav, a_wav, u_segs, a_segs in [
            ("s1u_s2a", wav1, wav2, s1_segs, s2_segs),
            ("s2u_s1a", wav2, wav1, s2_segs, s1_segs),
        ]:
            u_spans = [(s, e) for s, e, _ in u_segs]
            events = [
                {
                    "type": classify_event_type(txt, s, e, u_spans),
                    "start_ms": s,
                    "end_ms": e,
                    "text": txt,
                }
                for s, e, txt in a_segs
            ]
            recs = slice_conversation_into_windows(
                conv_id=f"ingcrowd_{stem}_{tag}",
                source="ingcrowd",
                user_wav=u_wav,
                asst_wav=a_wav,
                asst_events=events,
                out_wav_dir=out_wav_dir,
            )
            all_records.extend(recs)

    return all_records


def _parse_magichub_txt(txt_path: pathlib.Path) -> list[tuple[float, float, str]]:
    """Parse MagicHub `[start_s,end_s]\\tspk\\tgender\\ttext` lines, filtering calibration prompts."""
    segs: list[tuple[float, float, str]] = []
    line_re = re.compile(r"^\[([0-9.]+),([0-9.]+)\]\t([^\t]+)\t([^\t]+)\t(.*)$")
    for raw_line in txt_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = line_re.match(raw_line.strip())
        if not m:
            continue
        t1_ms = float(m.group(1)) * 1000.0
        t2_ms = float(m.group(2)) * 1000.0
        spk = m.group(3).strip()
        raw_text = m.group(5).strip()
        if spk == "0" or any(bad in raw_text for bad in _MAGICHUB_SKIP_SUBSTR):
            continue
        txt = clean_japanese_text(raw_text)
        if txt and t2_ms > t1_ms:
            segs.append((t1_ms, t2_ms, txt))
    return sorted(segs, key=lambda x: x[0])


def convert_magichub_dir(raw_dir: pathlib.Path, out_root: pathlib.Path) -> list[dict[str, Any]]:
    """Convert `MagicHub/Japanese_Spontaneous_Conversation_Training_Dataset` pairs."""
    out_wav_dir = out_root / "wavs"
    wav_files = sorted(raw_dir.rglob("*.wav"))
    txt_by_stem = {p.stem: p for p in raw_dir.rglob("*.txt") if p.parent.name == "TXT"}

    # Group paired speaker files by prefix before the final `_Gxxxx` speaker ID
    groups: dict[str, list[pathlib.Path]] = {}
    for wp in wav_files:
        parts = wp.stem.rsplit("_", 1)
        if len(parts) == 2 and wp.stem in txt_by_stem:
            groups.setdefault(parts[0], []).append(wp)

    all_records: list[dict[str, Any]] = []
    for conv_key, paths in sorted(groups.items()):
        if len(paths) != 2:
            continue
        p1, p2 = sorted(paths)
        s1_segs = _parse_magichub_txt(txt_by_stem[p1.stem])
        s2_segs = _parse_magichub_txt(txt_by_stem[p2.stem])
        if not s1_segs or not s2_segs:
            continue

        # Skip initial recording calibration phase (first ~40s until real conversation starts)
        first_real_ms = min(s1_segs[0][0], s2_segs[0][0])
        trim_ms = max(0.0, first_real_ms - 500.0)
        trim_samples = int(round(trim_ms * SAMPLE_RATE / 1000.0))

        wav1 = load_mono_16k(p1)[trim_samples:]
        wav2 = load_mono_16k(p2)[trim_samples:]
        s1_shifted = [(s - trim_ms, e - trim_ms, txt) for s, e, txt in s1_segs if s >= trim_ms]
        s2_shifted = [(s - trim_ms, e - trim_ms, txt) for s, e, txt in s2_segs if s >= trim_ms]

        for tag, u_wav, a_wav, u_segs, a_segs in [
            ("s1u_s2a", wav1, wav2, s1_shifted, s2_shifted),
            ("s2u_s1a", wav2, wav1, s2_shifted, s1_shifted),
        ]:
            u_spans = [(s, e) for s, e, _ in u_segs]
            events = [
                {
                    "type": classify_event_type(txt, s, e, u_spans),
                    "start_ms": s,
                    "end_ms": e,
                    "text": txt,
                }
                for s, e, txt in a_segs
            ]
            recs = slice_conversation_into_windows(
                conv_id=f"magichub_{conv_key}_{tag}",
                source="magichub",
                user_wav=u_wav,
                asst_wav=a_wav,
                asst_events=events,
                out_wav_dir=out_wav_dir,
            )
            all_records.extend(recs)

    return all_records


def convert_dailytalk_dir(raw_dir: pathlib.Path, out_root: pathlib.Path) -> list[dict[str, Any]]:
    """Convert `Rakuto/DailyTalkContiguous-ja` (ch0=SPEAKER_MAIN/asst, ch1=user)."""
    out_wav_dir = out_root / "wavs"
    all_records: list[dict[str, Any]] = []

    for json_path in sorted(raw_dir.rglob("*.json")):
        wav_path = json_path.with_suffix(".wav")
        if not wav_path.exists():
            continue
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        aligns = data.get("alignments", [])
        if not aligns:
            continue

        # Group character-level alignments into contiguous utterances split by >= 400ms gaps
        events: list[dict[str, Any]] = []
        cur_chars: list[str] = []
        cur_start = 0.0
        cur_end = 0.0

        def _flush() -> None:
            if not cur_chars:
                return
            txt = clean_japanese_text("".join(cur_chars))
            if txt:
                events.append(
                    {
                        "type": classify_event_type(txt, cur_start, cur_end),
                        "start_ms": cur_start,
                        "end_ms": cur_end,
                        "text": txt,
                    }
                )
            cur_chars.clear()

        for item in aligns:
            if len(item) < 3 or item[2] != "SPEAKER_MAIN":
                continue
            ch_txt, span = str(item[0]), item[1]
            s_ms, e_ms = float(span[0]) * 1000.0, float(span[1]) * 1000.0
            if cur_chars and (s_ms - cur_end) >= 400.0:
                _flush()
            if not cur_chars:
                cur_start = s_ms
            cur_chars.append(ch_txt)
            cur_end = max(cur_end, e_ms)
        _flush()

        if not events:
            continue

        wav_stereo, sr = sf.read(wav_path, dtype="float32")
        if wav_stereo.ndim != 2 or wav_stereo.shape[1] < 2:
            continue
        asst_wav = wav_stereo[:, 0]
        user_wav = wav_stereo[:, 1]
        if sr != SAMPLE_RATE:
            asst_wav = librosa.resample(asst_wav, orig_sr=sr, target_sr=SAMPLE_RATE)
            user_wav = librosa.resample(user_wav, orig_sr=sr, target_sr=SAMPLE_RATE)

        recs = slice_conversation_into_windows(
            conv_id=f"dailytalk_{json_path.stem}",
            source="dailytalk_ja",
            user_wav=user_wav,
            asst_wav=asst_wav,
            asst_events=events,
            out_wav_dir=out_wav_dir,
        )
        all_records.extend(recs)

    return all_records
