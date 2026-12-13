#!/usr/bin/env python3
"""Stage 2 offline cache extractor: dumps `(gemma_hidden_t, qwen_text_ids, target_codes)` per turn.

Runs Gemma 4 12B (Stage 1 checkpoint, NF4 4-bit) ONCE over the dataset to extract 3840-dim
hidden states at every 80 ms tick, unloads Gemma 4, then obtains 12.5 Hz 16-codebook targets
(either by encoding `assistant_audio_path` if present, or synthesizing with FastQwen3Talker).
This decouples Stage 2 training so RX 9070 XT only loads Qwen3-TTS 0.6B + Projector (~5 GiB VRAM).
"""

from __future__ import annotations

import argparse
import gc
import json
import pathlib
from typing import Any

import librosa
import numpy as np
from peft import PeftModel
import soundfile as sf
import torch
from transformers import AutoConfig, AutoModelForMultimodalLM, AutoTokenizer, BitsAndBytesConfig

from yachi.duplex import (
    DEFAULT_SYSTEM_PROMPT,
    SAMPLE_RATE,
    DuplexTokens,
    attach_merged_control_logit_hook,
    build_training_example,
    ms_to_tick,
)
from yachi.fast_lora import optimize_peft_for_inference
from yachi.talker import FastQwen3Talker


def _load_mono_16k(path: pathlib.Path) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != SAMPLE_RATE:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)
    return wav.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract offline Stage 2 hidden-state & codec cache")
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--val-manifest", type=pathlib.Path, default=None)
    parser.add_argument("--val-out", type=pathlib.Path, default=None)
    parser.add_argument("--max-records", type=int, default=0, help="Stratified subset size for train (0=all)")
    parser.add_argument("--max-val-records", type=int, default=0, help="Stratified subset size for val (0=all)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--thinker-model", type=str, default="cache/gemma-4-12B-it-nf4")
    parser.add_argument("--lora-checkpoint", type=pathlib.Path, default=None)
    parser.add_argument("--speaker", type=str, default="ono_anna")
    parser.add_argument("--language", type=str, default="japanese")
    parser.add_argument("--max-ticks", type=int, default=180)
    args = parser.parse_args()

    def _load_records(manifest_path: pathlib.Path, limit: int) -> tuple[pathlib.Path, list[dict[str, Any]]]:
        import random

        all_recs = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        # Keep only records with at least one spoken/backchannel turn
        all_recs = [
            r for r in all_recs
            if any(ev.get("type") in ("speak", "bc") and ev.get("text") for ev in r.get("events", []))
        ]
        if limit > 0 and len(all_recs) > limit:
            rng = random.Random(args.seed)
            by_src: dict[str, list[dict[str, Any]]] = {}
            for r in all_recs:
                src = str(r.get("id", "unknown")).split("_")[0]
                by_src.setdefault(src, []).append(r)
            for lst in by_src.values():
                rng.shuffle(lst)
            chosen: list[dict[str, Any]] = []
            keys = sorted(by_src.keys())
            while len(chosen) < limit:
                progressed = False
                for k in keys:
                    if by_src[k] and len(chosen) < limit:
                        chosen.append(by_src[k].pop())
                        progressed = True
                if not progressed:
                    break
            all_recs = chosen
        return manifest_path.parent, all_recs

    splits: list[tuple[str, pathlib.Path, pathlib.Path, list[dict[str, Any]]]] = []
    train_root, train_recs = _load_records(args.manifest, args.max_records)
    splits.append(("train", train_root, args.out, train_recs))
    if args.val_manifest is not None and args.val_out is not None:
        val_root, val_recs = _load_records(args.val_manifest, args.max_val_records)
        splits.append(("val", val_root, args.val_out, val_recs))

    # ── Phase 1: Extract Gemma 4 12B hidden states per 80 ms tick ──
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(
        args.lora_checkpoint if args.lora_checkpoint is not None else args.thinker_model
    )
    tokens = DuplexTokens.from_tokenizer(tokenizer)

    model_cfg = AutoConfig.from_pretrained(args.thinker_model)
    is_pre_q = hasattr(model_cfg, "quantization_config") and model_cfg.quantization_config is not None
    load_kwargs: dict[str, Any] = {
        "device_map": {"": 0},
        "low_cpu_mem_usage": True,
        "attn_implementation": "sdpa",
        "dtype": torch.bfloat16,
    }
    if not is_pre_q:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    print(f"[stage2-cache] Phase 1: Loading Thinker ({args.thinker_model})...")
    thinker = AutoModelForMultimodalLM.from_pretrained(args.thinker_model, **load_kwargs)
    if args.lora_checkpoint is not None:
        thinker = PeftModel.from_pretrained(thinker, args.lora_checkpoint)
        thinker = optimize_peft_for_inference(thinker)
    else:
        attach_merged_control_logit_hook(thinker, args.thinker_model)
    thinker.eval()
    torch.cuda.empty_cache()

    extracted_by_split: dict[str, list[dict[str, Any]]] = {}
    with torch.inference_mode():
        for split_name, root_dir, _out_p, records in splits:
            extracted_turns: list[dict[str, Any]] = []
            for idx, rec in enumerate(records):
                audio_p = pathlib.Path(rec["user_audio_path"])
                if not audio_p.is_absolute():
                    audio_p = root_dir / audio_p
                wav = _load_mono_16k(audio_p)
                ex = build_training_example(
                    wav,
                    rec["events"],
                    tokenizer,
                    tokens,
                    system_prompt=rec.get("system_prompt", DEFAULT_SYSTEM_PROMPT),
                    max_ticks=args.max_ticks,
                )

                out = thinker(
                    input_ids=ex["input_ids"].unsqueeze(0).to(device),
                    input_features=ex["input_features"].unsqueeze(0).to(device, dtype=torch.bfloat16),
                    input_features_mask=ex["input_features_mask"].unsqueeze(0).to(device),
                    use_cache=False,
                    output_hidden_states=True,
                )
                last_h = out.hidden_states[-1][0]  # (seq_len, 3840)
                y_positions = (ex["labels"] != -100).nonzero(as_tuple=False).squeeze(-1)
                a1_positions = (y_positions - 1).clamp_min(0)
                tick_hiddens = last_h[a1_positions].to(dtype=torch.bfloat16, device="cpu")  # (T, 3840)

                for ev_i, ev in enumerate(rec["events"]):
                    if ev.get("type") not in ("speak", "bc") or not ev.get("text"):
                        continue
                    t0 = ms_to_tick(float(ev["start_ms"]))
                    if t0 >= tick_hiddens.shape[0]:
                        continue
                    end_ms = ev.get("stop_ms") or ev.get("end_ms")
                    t1 = ms_to_tick(float(end_ms)) if end_ms is not None else min(tick_hiddens.shape[0], t0 + 40)
                    t1 = max(t0 + 1, min(tick_hiddens.shape[0], t1))
                    extracted_turns.append(
                        {
                            "id": f"{rec['id']}_ev{ev_i}",
                            "event_type": ev["type"],
                            "text": ev["text"],
                            "gemma_hiddens": tick_hiddens[t0:t1].clone(),  # (T_ev, 3840) bf16
                        }
                    )
                if (idx + 1) % 25 == 0 or (idx + 1) == len(records):
                    print(f"  Phase 1 [{split_name}]: {idx + 1}/{len(records)} records ({len(extracted_turns)} turns)")
            extracted_by_split[split_name] = extracted_turns

    del thinker
    gc.collect()
    torch.cuda.empty_cache()

    # ── Phase 2: Generate/align 12.5 Hz Qwen3-TTS target codec sequences per turn ──
    total_turns = sum(len(v) for v in extracted_by_split.values())
    print(f"[stage2-cache] Phase 2: Generating 12.5 Hz codec targets for {total_turns} turns...")
    talker = FastQwen3Talker(
        device="cuda:0",
        dtype=torch.bfloat16,
        speaker=args.speaker,
        language=args.language,
        compile_code_predictor=True,
    )

    with torch.inference_mode():
        for split_name, _root_dir, out_path, _records in splits:
            extracted_turns = extracted_by_split[split_name]
            cached_items: list[dict[str, Any]] = []
            for i, turn in enumerate(extracted_turns):
                qwen_ids = talker.tokenizer.encode(turn["text"], add_special_tokens=False)
                if not qwen_ids:
                    continue
                talker.reset_turn(speaker=args.speaker, language=args.language)
                codes_list: list[torch.Tensor] = []
                max_f = max(len(qwen_ids) + 40, turn["gemma_hiddens"].shape[0] + 10)
                for step_i in range(min(max_f, 180)):
                    tid = qwen_ids[step_i] if step_i < len(qwen_ids) else None
                    t_out = talker.step(tid, is_eos=(step_i >= len(qwen_ids)), decode_audio=False, do_sample=False)
                    if t_out.finished:
                        break
                    if t_out.codes is not None:
                        codes_list.append(t_out.codes.cpu())
                if not codes_list:
                    continue
                target_codes = torch.stack(codes_list, dim=-1)  # (16, L_codec)
                L = target_codes.shape[1]
                gh = turn["gemma_hiddens"]
                if gh.shape[0] < L:
                    pad = gh[-1:].expand(L - gh.shape[0], -1)
                    gh_aligned = torch.cat([gh, pad], dim=0)
                else:
                    gh_aligned = gh[:L]

                cached_items.append(
                    {
                        "id": turn["id"],
                        "event_type": turn["event_type"],
                        "text": turn["text"],
                        "qwen_text_ids": torch.tensor(qwen_ids, dtype=torch.long),
                        "target_codes": target_codes.to(torch.int32),  # (16, L)
                        "gemma_hiddens": gh_aligned.contiguous(),  # (L, 3840) bf16
                    }
                )
                if (i + 1) % 25 == 0 or (i + 1) == len(extracted_turns):
                    print(f"  Phase 2 [{split_name}]: {i + 1}/{len(extracted_turns)} turns cached")

            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(cached_items, out_path)
            size_mb = out_path.stat().st_size / (1024**2)
            print(f"[stage2-cache] Saved {len(cached_items)} [{split_name}] turns to {out_path} ({size_mb:.1f} MiB)")


if __name__ == "__main__":
    main()
