#!/usr/bin/env python3
"""Merge a Stage 1 QLoRA + control-token adapter into Gemma 4 12B and export pre-quantized NF4.

Memory-safe streaming exact merge for 16 GiB VRAM + 30 GiB RAM machines:
  1. Loads `cache/gemma-4-12B-it-nf4` (~7.2 GiB VRAM, ~1 GiB RAM) as the target container.
  2. Streams original exact BF16 tensors one-by-one from the HF safetensors cache via mmap
     (with posix_fadvise DONTNEED so OS page cache never bloats).
  3. Adds `scaling * (lora_B @ lora_A)` in FP32 on GPU, casts to BF16, and quantizes once
     to NF4 double-quant (`bitsandbytes.functional.quantize_4bit`), avoiding both 24 GiB host
     RAM spikes and NF4 double-quantization error.
  4. Applies `trainable_tokens_delta` to `embed_tokens` (and tied `lm_head`) rows `[6,7,8,9]`.
  5. Saves the merged pre-quantized NF4 model (~7.2 GiB) for ~35 ms/tick real-time inference.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pathlib
import shutil
import time

import bitsandbytes as bnb
from huggingface_hub import snapshot_download
from safetensors import safe_open
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor


def _find_bf16_weight_files(base_model: str) -> tuple[pathlib.Path, dict[str, pathlib.Path]]:
    """Return (snapshot_dir, {tensor_key: safetensors_path}) for the BF16 base model."""
    src_path = pathlib.Path(base_model)
    if src_path.exists():
        snap_dir = src_path
    else:
        snap_dir = pathlib.Path(snapshot_download(base_model, local_files_only=True))

    idx_path = snap_dir / "model.safetensors.index.json"
    if idx_path.exists():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        weight_map = {k: snap_dir / v for k, v in idx["weight_map"].items()}
        return snap_dir, weight_map

    single_path = snap_dir / "model.safetensors"
    if single_path.exists():
        with safe_open(single_path, framework="pt", device="cpu") as f:
            weight_map = {k: single_path for k in f.keys()}
        return snap_dir, weight_map

    raise FileNotFoundError(f"Could not find safetensors weights in {snap_dir}")


def _resolve_module(root: torch.nn.Module, dotted_path: str) -> torch.nn.Module:
    mod = root
    for part in dotted_path.split("."):
        mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
    return mod


def main() -> None:
    parser = argparse.ArgumentParser(description="Streaming exact Stage 1 LoRA merge -> NF4")
    parser.add_argument("--base-nf4", type=str, default="cache/gemma-4-12B-it-nf4")
    parser.add_argument("--base-bf16", type=str, default="google/gemma-4-12B-it")
    parser.add_argument("--lora-checkpoint", type=pathlib.Path, required=True)
    parser.add_argument("--out-nf4", type=pathlib.Path, default=pathlib.Path("cache/yachi-12b-stage1-nf4"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")

    adapter_cfg = json.loads((args.lora_checkpoint / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(adapter_cfg["r"])
    alpha = float(adapter_cfg["lora_alpha"])
    scaling = alpha / r
    token_indices = adapter_cfg.get("trainable_token_indices") or []
    print(f"[merge] Adapter: {args.lora_checkpoint} (r={r}, alpha={alpha}, scaling={scaling}, trainable_tokens={token_indices})")

    print(f"[merge] Loading NF4 container from {args.base_nf4}...")
    model = AutoModelForMultimodalLM.from_pretrained(
        args.base_nf4,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
    )
    processor = AutoProcessor.from_pretrained(args.base_nf4)

    _, weight_map = _find_bf16_weight_files(args.base_bf16)

    # Load all adapter tensors (~130 MB) into CPU RAM
    adapter_tensors: dict[str, torch.Tensor] = {}
    with safe_open(args.lora_checkpoint / "adapter_model.safetensors", framework="pt", device="cpu") as f:
        for k in f.keys():
            adapter_tensors[k] = f.get_tensor(k)

    # Group LoRA A/B pairs by module path (stripping PEFT "base_model.model." prefix)
    lora_pairs: dict[str, dict[str, torch.Tensor]] = {}
    token_delta: torch.Tensor | None = None
    for k, tensor in adapter_tensors.items():
        if k.endswith("token_adapter.trainable_tokens_delta"):
            token_delta = tensor
            continue
        if not k.startswith("base_model.model."):
            raise ValueError(f"Unexpected adapter key prefix: {k}")
        rel = k[len("base_model.model.") :]
        if rel.endswith(".lora_A.weight"):
            mod_path = rel[: -len(".lora_A.weight")]
            lora_pairs.setdefault(mod_path, {})["A"] = tensor
        elif rel.endswith(".lora_B.weight"):
            mod_path = rel[: -len(".lora_B.weight")]
            lora_pairs.setdefault(mod_path, {})["B"] = tensor
        else:
            raise ValueError(f"Unhandled adapter key: {k}")

    print(f"[merge] Streaming exact BF16 merge + NF4 re-quantization for {len(lora_pairs)} modules...")
    open_files: dict[pathlib.Path, object] = {}
    open_fds: dict[pathlib.Path, int] = {}
    try:
        merged_count = 0
        for mod_path, pair in sorted(lora_pairs.items()):
            w_key = f"{mod_path}.weight"
            if w_key not in weight_map:
                raise KeyError(f"Base BF16 key {w_key} not found in {args.base_bf16}")
            st_path = weight_map[w_key]
            if st_path not in open_files:
                open_files[st_path] = safe_open(st_path, framework="pt", device="cpu")
                open_fds[st_path] = os.open(st_path, os.O_RDONLY)

            w_bf16 = open_files[st_path].get_tensor(w_key).to(device=device, dtype=torch.float32)
            lora_a = pair["A"].to(device=device, dtype=torch.float32)
            lora_b = pair["B"].to(device=device, dtype=torch.float32)

            w_merged = (w_bf16 + scaling * (lora_b @ lora_a)).to(torch.bfloat16)
            del w_bf16, lora_a, lora_b

            mod = _resolve_module(model, mod_path)
            old_w = mod.weight
            q_data, q_state = bnb.functional.quantize_4bit(
                w_merged,
                blocksize=old_w.blocksize,
                compress_statistics=old_w.compress_statistics,
                quant_type=old_w.quant_type,
                quant_storage=old_w.quant_storage,
            )
            mod.weight = bnb.nn.Params4bit(
                q_data,
                requires_grad=False,
                quant_state=q_state,
                blocksize=old_w.blocksize,
                compress_statistics=old_w.compress_statistics,
                quant_type=old_w.quant_type,
                quant_storage=old_w.quant_storage,
                module=mod,
                bnb_quantized=True,
            )
            del w_merged, old_w
            merged_count += 1

            if merged_count % 32 == 0 or merged_count == len(lora_pairs):
                # Drop read-only page cache for the huge BF16 safetensors file
                for fd in open_fds.values():
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
                torch.cuda.empty_cache()
                vram_gb = torch.cuda.memory_allocated(0) / (1024**3)
                print(f"  merged {merged_count}/{len(lora_pairs)} modules | VRAM alloc={vram_gb:.2f} GiB")
    finally:
        for fd in open_fds.values():
            os.close(fd)
        open_files.clear()

    # Apply control-token embeddings via index_copy (matching PEFT TrainableTokensLayer.merge)
    # and save original W_orig[6:10] (30 KB) so lm_head matches Stage 1's W_orig + delta logits.
    w_orig_ctrl: torch.Tensor | None = None
    if token_delta is not None and token_indices:
        emb = model.get_input_embeddings()
        lm = model.get_output_embeddings()
        idx_t = torch.tensor(token_indices, dtype=torch.long, device=emb.weight.device)
        delta_t = token_delta.to(device=emb.weight.device, dtype=emb.weight.dtype)
        with torch.no_grad():
            w_orig_ctrl = emb.weight.data[idx_t].detach().cpu().clone()
            emb.weight.data[idx_t] = delta_t
        if hasattr(model, "tie_weights"):
            model.tie_weights()
        tied = emb.weight.data_ptr() == lm.weight.data_ptr()
        diff_norm = float((delta_t.float().cpu() - w_orig_ctrl.float()).norm().item())
        print(
            f"[merge] Replaced embed_tokens rows {token_indices} via index_copy "
            f"(shift_norm={diff_norm:.4f}, lm_head tied={tied})"
        )
        if not tied:
            with torch.no_grad():
                lm.weight.data[idx_t] = emb.weight.data[idx_t]

    del adapter_tensors, lora_pairs
    gc.collect()
    torch.cuda.empty_cache()

    if args.out_nf4.exists():
        shutil.rmtree(args.out_nf4)
    args.out_nf4.mkdir(parents=True, exist_ok=True)

    print(f"[merge] Saving merged pre-quantized NF4 model to {args.out_nf4}...")
    model.save_pretrained(args.out_nf4, max_shard_size="4GB", save_original_format=False)
    processor.save_pretrained(args.out_nf4)

    if w_orig_ctrl is not None and token_indices:
        # During Stage 1 training, embed_tokens[6:10] used `delta` while tied lm_head used `W_orig[6:10]`
        # (because PEFT ParameterDict keys end in `.default`). With tied `emb[6:10] = delta`, adding
        # `W_orig[6:10] - delta` in lm_head reproduces Stage 1's exact control logits at 30 KB cost.
        lm_head_offset = (w_orig_ctrl.float() - delta_t.float().cpu()).to(w_orig_ctrl.dtype)
        torch.save(
            {"token_indices": [int(i) for i in token_indices], "weight_offset": lm_head_offset},
            args.out_nf4 / "ctrl_lm_head_offset.pt",
        )
        print(f"[merge] Saved 30 KB lm_head control-token offset to {args.out_nf4 / 'ctrl_lm_head_offset.pt'}")

    meta_src = args.lora_checkpoint / "duplex_meta.json"
    if meta_src.exists():
        meta = json.loads(meta_src.read_text(encoding="utf-8"))
        meta["merged_from"] = str(args.lora_checkpoint)
        (args.out_nf4 / "duplex_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    size_gb = sum(p.stat().st_size for p in args.out_nf4.rglob("*") if p.is_file()) / (1024**3)
    print(f"[merge] Done in {time.perf_counter() - t0:.1f}s! Pre-quantized NF4 ready at {args.out_nf4} ({size_gb:.2f} GiB)")


if __name__ == "__main__":
    main()
