#!/usr/bin/env python3
"""Download and convert open Japanese Full-Duplex datasets into unified Yachi-12B format.

Downloads 3 ungated 2-speaker Japanese conversational datasets from Hugging Face:
  1. IngCrowd/japanese-themed-dialogue (~665 MB, real human stereo + ELAN timestamps)
  2. MagicHub/Japanese_Spontaneous_Conversation_Training_Dataset (~1.14 GB, real human 2ch)
  3. Rakuto/DailyTalkContiguous-ja (stereo 16 kHz + char-level alignments; configurable limit)

Converts all sources into 14.4s (180-tick) windows with paired user/assistant 16 kHz WAVs
and splits cleanly by conversation ID into `data/yachi_ja/train.jsonl` and `val.jsonl`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import pathlib
import random

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from yachi.data.converters import (
    convert_dailytalk_dir,
    convert_ingcrowd_dir,
    convert_magichub_dir,
)


def download_ingcrowd(raw_root: pathlib.Path) -> pathlib.Path:
    dst = raw_root / "ingcrowd"
    print("[collect] Downloading IngCrowd/japanese-themed-dialogue (real human 2ch, ~665 MB)...")
    snapshot_download(
        repo_id="IngCrowd/japanese-themed-dialogue",
        repo_type="dataset",
        local_dir=str(dst),
        allow_patterns=["*.eaf", "*_individual_audio1.wav", "*_individual_audio2.wav"],
    )
    return dst


def download_magichub(raw_root: pathlib.Path) -> pathlib.Path:
    dst = raw_root / "magichub"
    print("[collect] Downloading MagicHub/Japanese_Spontaneous_Conversation_Training_Dataset (~1.14 GB)...")
    snapshot_download(
        repo_id="MagicHub/Japanese_Spontaneous_Conversation_Training_Dataset",
        repo_type="dataset",
        local_dir=str(dst),
        allow_patterns=["**/WAV/*.wav", "**/TXT/*.txt"],
    )
    return dst


def download_dailytalk(raw_root: pathlib.Path, limit: int) -> pathlib.Path:
    dst = raw_root / "dailytalk_ja"
    dst.mkdir(parents=True, exist_ok=True)
    if limit == 0:
        print("[collect] Downloading ALL of Rakuto/DailyTalkContiguous-ja (~5.5 GB)...")
        snapshot_download(
            repo_id="Rakuto/DailyTalkContiguous-ja",
            repo_type="dataset",
            local_dir=str(dst),
            allow_patterns=["data/*.wav", "data/*.json"],
        )
        return dst

    print(f"[collect] Downloading first {limit} dialogues from Rakuto/DailyTalkContiguous-ja...")
    api = HfApi()
    files = [s.rfilename for s in api.dataset_info("Rakuto/DailyTalkContiguous-ja").siblings]
    json_ids = sorted(
        [pathlib.Path(f).stem for f in files if f.startswith("data/") and f.endswith(".json")],
        key=lambda s: int(s) if s.isdigit() else 999999,
    )[:limit]

    patterns = []
    for fid in json_ids:
        patterns.append(f"data/{fid}.json")
        patterns.append(f"data/{fid}.wav")

    snapshot_download(
        repo_id="Rakuto/DailyTalkContiguous-ja",
        repo_type="dataset",
        local_dir=str(dst),
        allow_patterns=patterns,
    )
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect & prepare open Japanese Full-Duplex data")
    parser.add_argument("--raw-dir", type=pathlib.Path, default=pathlib.Path("data/raw"))
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("data/yachi_ja"))
    parser.add_argument(
        "--dailytalk-limit",
        type=int,
        default=200,
        help="Max Rakuto/DailyTalkContiguous-ja dialogues to fetch (0 = all 2515; default 200 avoids unauth rate limits)",
    )
    parser.add_argument("--skip-ingcrowd", action="store_true")
    parser.add_argument("--skip-magichub", action="store_true")
    parser.add_argument("--skip-dailytalk", action="store_true")
    parser.add_argument("--val-ratio", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[dict] = []

    if not args.skip_ingcrowd:
        ing_dir = download_ingcrowd(args.raw_dir)
        recs = convert_ingcrowd_dir(ing_dir, args.out_dir)
        print(f"  -> IngCrowd converted: {len(recs)} windows")
        all_records.extend(recs)

    if not args.skip_magichub:
        mh_dir = download_magichub(args.raw_dir)
        recs = convert_magichub_dir(mh_dir, args.out_dir)
        print(f"  -> MagicHub converted: {len(recs)} windows")
        all_records.extend(recs)

    if not args.skip_dailytalk:
        dt_dir = download_dailytalk(args.raw_dir, limit=args.dailytalk_limit)
        recs = convert_dailytalk_dir(dt_dir, args.out_dir)
        print(f"  -> DailyTalkContiguous-ja converted: {len(recs)} windows")
        all_records.extend(recs)

    if not all_records:
        raise RuntimeError("No records converted! Check download options.")

    # Split cleanly by base conversation ID (strip _s1u_s2a / _s2u_s1a suffix so no speaker leakage)
    def _base_conv(rec: dict) -> str:
        cid = rec["conv_id"]
        for suf in ("_s1u_s2a", "_s2u_s1a"):
            if cid.endswith(suf):
                return cid[: -len(suf)]
        return cid

    by_source_convs: dict[str, list[str]] = {}
    for rec in all_records:
        by_source_convs.setdefault(rec["source"], []).append(_base_conv(rec))

    rng = random.Random(args.seed)
    val_convs: set[str] = set()
    for src, cids in by_source_convs.items():
        uniq = sorted(set(cids))
        rng.shuffle(uniq)
        n_val = max(1, int(round(len(uniq) * args.val_ratio)))
        val_convs.update(uniq[:n_val])

    train_recs = [r for r in all_records if _base_conv(r) not in val_convs]
    val_recs = [r for r in all_records if _base_conv(r) in val_convs]
    rng.shuffle(train_recs)

    for name, split in [("train", train_recs), ("val", val_recs)]:
        out_p = args.out_dir / f"{name}.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for r in split:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Summary statistics
    total_hours = sum(r["duration_ms"] for r in all_records) / 3_600_000.0
    src_counts = Counter(r["source"] for r in all_records)
    ev_counts = Counter(ev["type"] for r in all_records for ev in r["events"])
    print("\n=== Yachi-12B Japanese Full-Duplex Dataset Ready ===")
    print(f"Output dir     : {args.out_dir}")
    print(f"Total windows  : {len(all_records)} (train={len(train_recs)}, val={len(val_recs)})")
    print(f"Total duration : {total_hours:.2f} hours (14.4s / 180-tick windows)")
    print(f"By source      : {dict(src_counts)}")
    print(f"Assistant evs  : {dict(ev_counts)} (speak + backchannel)")


if __name__ == "__main__":
    main()
