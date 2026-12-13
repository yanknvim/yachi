#!/usr/bin/env python3
"""Assemble balanced, high-signal Yachi-12B v2 Full-Duplex dataset (`data/yachi_ja_v2/`).

Combines:
  1. `assistant_synth` (~35%): diverse Japanese assistant greetings, multi-turn Q&A,
     silence-hold, backchannel, and barge-in windows (`data/assistant_synth_ja/`)
  2. `dailytalk_ja`    (~45%): real conversational Japanese turn-taking (`data/raw/dailytalk_ja/`)
  3. `ingcrowd` + `magichub` (~20%): real human 2ch acoustics & natural backchannels,
     filtered to avoid passive listener-only bias (caps pure-BC-only windows).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
import pathlib
import random
from typing import Any

from yachi.data.converters import (
    convert_dailytalk_dir,
    convert_ingcrowd_dir,
    convert_magichub_dir,
)


def _base_conv(rec: dict[str, Any]) -> str:
    cid = str(rec.get("conv_id", rec["id"]))
    for suf in ("_s1u_s2a", "_s2u_s1a"):
        if cid.endswith(suf):
            return cid[: -len(suf)]
    return cid


def _rebalance_passive_corpus(
    recs: list[dict[str, Any]],
    *,
    max_total: int,
    max_bc_only_ratio: float,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Keep responsive (`speak`) windows preferentially and cap pure-backchannel windows."""
    with_speak = [r for r in recs if any(ev["type"] == "speak" for ev in r["events"])]
    bc_only = [r for r in recs if not any(ev["type"] == "speak" for ev in r["events"])]
    rng.shuffle(with_speak)
    rng.shuffle(bc_only)

    bc_cap = int(round(max_total * max_bc_only_ratio))
    chosen_bc = bc_only[:bc_cap]
    chosen_speak = with_speak[: max(0, max_total - len(chosen_bc))]
    out = chosen_speak + chosen_bc
    rng.shuffle(out)
    return out


def _relativize(rec: dict[str, Any], src_root: pathlib.Path, dst_root: pathlib.Path) -> dict[str, Any]:
    out = dict(rec)
    for key in ("user_audio_path", "assistant_audio_path"):
        val = out.get(key)
        if val:
            abs_p = pathlib.Path(val)
            if not abs_p.is_absolute():
                abs_p = (src_root / abs_p).resolve()
            out[key] = os.path.relpath(abs_p, dst_root.resolve())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build balanced Yachi-12B v2 Full-Duplex dataset")
    parser.add_argument("--raw-dir", type=pathlib.Path, default=pathlib.Path("data/raw"))
    parser.add_argument("--synth-dir", type=pathlib.Path, default=pathlib.Path("data/assistant_synth_ja"))
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("data/yachi_ja_v2"))
    parser.add_argument("--max-dailytalk-train", type=int, default=1800)
    parser.add_argument("--max-ingcrowd-train", type=int, default=350)
    parser.add_argument("--max-magichub-train", type=int, default=450)
    parser.add_argument("--val-ratio", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    real_cache_dir = args.out_dir / "real_cache"
    real_cache_dir.mkdir(parents=True, exist_ok=True)

    # 1) Convert real corpora with cleaned tags & >=240ms start filter
    print("[v2] Converting DailyTalkContiguous-ja...")
    dt_recs = convert_dailytalk_dir(args.raw_dir / "dailytalk_ja", real_cache_dir)
    print(f"  -> dailytalk_ja: {len(dt_recs)} windows")

    print("[v2] Converting IngCrowd...")
    ing_recs = convert_ingcrowd_dir(args.raw_dir / "ingcrowd", real_cache_dir)
    print(f"  -> ingcrowd: {len(ing_recs)} windows")

    print("[v2] Converting MagicHub...")
    mh_recs = convert_magichub_dir(args.raw_dir / "magichub", real_cache_dir)
    print(f"  -> magichub: {len(mh_recs)} windows")

    # Split real corpora cleanly by base conversation ID
    def _split_by_conv(recs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        convs = sorted({_base_conv(r) for r in recs})
        rng.shuffle(convs)
        n_val = max(1, int(round(len(convs) * args.val_ratio)))
        val_set = set(convs[:n_val])
        tr = [r for r in recs if _base_conv(r) not in val_set]
        va = [r for r in recs if _base_conv(r) in val_set]
        return tr, va

    dt_tr, dt_va = _split_by_conv(dt_recs)
    ing_tr, ing_va = _split_by_conv(ing_recs)
    mh_tr, mh_va = _split_by_conv(mh_recs)

    # Rebalance train splits so responsive dialogues dominate (~80%) while preserving real-mic acoustics (~20%)
    rng.shuffle(dt_tr)
    dt_tr = dt_tr[: args.max_dailytalk_train]
    ing_tr = _rebalance_passive_corpus(ing_tr, max_total=args.max_ingcrowd_train, max_bc_only_ratio=0.12, rng=rng)
    mh_tr = _rebalance_passive_corpus(mh_tr, max_total=args.max_magichub_train, max_bc_only_ratio=0.12, rng=rng)

    # Cap val splits reasonably so eval stays fast and balanced
    rng.shuffle(dt_va)
    rng.shuffle(ing_va)
    rng.shuffle(mh_va)
    real_train = [_relativize(r, real_cache_dir, args.out_dir) for r in (dt_tr + ing_tr + mh_tr)]
    real_val = [_relativize(r, real_cache_dir, args.out_dir) for r in (dt_va[:120] + ing_va[:40] + mh_va[:40])]

    # 2) Load synthetic Japanese assistant corpus (filter out any LLM placeholder artifacts)
    bad_placeholders = ("ユーザー1", "ユーザー2", "ユーザー3", "アシスタント1", "アシスタント2", "アシスタント3", "前半", "後半")
    synth_train: list[dict[str, Any]] = []
    synth_val: list[dict[str, Any]] = []
    for split, dst in [("train", synth_train), ("val", synth_val)]:
        sp = args.synth_dir / f"{split}.jsonl"
        if sp.exists():
            for line in sp.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    all_txt = " ".join(str(ev.get("text", "")) for ev in rec.get("events", []))
                    if any(bp in all_txt for bp in bad_placeholders):
                        continue
                    dst.append(_relativize(rec, args.synth_dir, args.out_dir))

    train_all = real_train + synth_train
    val_all = real_val + synth_val
    rng.shuffle(train_all)
    rng.shuffle(val_all)

    for split, recs in [("train", train_all), ("val", val_all)]:
        out_p = args.out_dir / f"{split}.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tr_src = Counter(r["source"] for r in train_all)
    va_src = Counter(r["source"] for r in val_all)
    ev_types = Counter(ev["type"] for r in train_all for ev in r["events"])
    speak_win_ratio = sum(1 for r in train_all if any(e["type"] == "speak" for e in r["events"])) / max(1, len(train_all))
    print(f"\n=== Yachi-12B v2 Balanced Dataset Ready: {args.out_dir} ===")
    print(f"Train windows : {len(train_all)} | by source: {dict(tr_src)}")
    print(f"Val windows   : {len(val_all)} | by source: {dict(va_src)}")
    print(f"Train events  : {dict(ev_types)} | windows with >=1 <SPEAK>: {speak_win_ratio:.1%}")


if __name__ == "__main__":
    main()
