"""Stage 1 Trainer: Gemma 4 12B 4-bit QLoRA for 80 ms Synchronous Full-Duplex Control."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import pathlib
import random
import time
from typing import Any

import bitsandbytes as bnb
import numpy as np
from peft import LoraConfig, PeftModel, get_peft_model
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForMultimodalLM, AutoTokenizer, BitsAndBytesConfig
import yaml

from yachi.compat import enable_low_vram_bnb_loading
from yachi.data import DuplexDataCollator, DuplexJsonlDataset
from yachi.duplex import DuplexTokens, attach_tied_control_logit_hook


@dataclass
class Stage1Config:
    model_id: str = "google/gemma-4-12B-it"
    train_manifest: str = "data/synth_ja/train.jsonl"
    val_manifest: str = "data/synth_ja/val.jsonl"
    output_dir: str = "checkpoints/yachi_stage1_qlora"
    resume_from: str | None = None

    max_ticks: int = 180
    non_sil_loss_weight: float = 4.0
    ctrl_loss_weight: float = 12.0
    dense_text: bool = True
    audio_augment: bool = True

    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    train_control_tokens: bool = True

    batch_size: int = 1
    grad_accum_steps: int = 8
    epochs: int = 3
    max_steps: int = -1
    learning_rate: float = 1.5e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    seed: int = 42
    log_every: int = 1
    eval_every: int = 50
    max_eval_samples: int = 32
    save_every: int = 50

    @classmethod
    def from_yaml(cls, path: str | pathlib.Path) -> "Stage1Config":
        data = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8")) or {}
        return cls(**data)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_duplex_loss_and_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    loss_weights: torch.Tensor,
    tokens: DuplexTokens,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Memory-efficient shifted weighted cross-entropy computed only on valid Y_t positions."""
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    shift_weights = loss_weights[:, 1:]

    valid_mask = shift_labels != -100
    valid_labels = shift_labels[valid_mask]
    if valid_labels.numel() == 0:
        zero = logits.sum() * 0.0
        return zero, {"loss": 0.0, "sil_acc": 0.0, "ctrl_acc": 0.0, "text_acc": 0.0}

    # Filter before upcasting to FP32: reduces vocab-sized logit buffer by ~3x
    valid_logits = shift_logits[valid_mask].float()
    valid_weights = shift_weights[valid_mask].float()

    per_tok_loss = F.cross_entropy(valid_logits, valid_labels, reduction="none")
    loss = (per_tok_loss * valid_weights).sum() / valid_weights.sum().clamp_min(1.0)

    with torch.no_grad():
        preds = valid_logits.argmax(dim=-1)
        correct = preds == valid_labels

        sil_mask = valid_labels == tokens.sil_id
        ctrl_mask = (
            (valid_labels == tokens.speak_id)
            | (valid_labels == tokens.bc_id)
            | (valid_labels == tokens.stop_id)
        )
        text_mask = ~(sil_mask | ctrl_mask)

        def _acc(m: torch.Tensor) -> float:
            n = int(m.sum().item())
            return float(correct[m].float().mean().item()) if n > 0 else float("nan")

        metrics = {
            "loss": float(loss.detach().item()),
            "sil_acc": _acc(sil_mask),
            "ctrl_acc": _acc(ctrl_mask),
            "text_acc": _acc(text_mask),
        }

    return loss, metrics


def load_qlora_model(cfg: Stage1Config, tokens: DuplexTokens):
    """Load Gemma 4 12B in NF4 4-bit and attach LoRA + selective control-token adapters."""
    enable_low_vram_bnb_loading()
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats(0)

    print(f"[stage1] Loading {cfg.model_id} in NF4 4-bit...")
    model_cfg = AutoConfig.from_pretrained(cfg.model_id)
    is_pre_quantized = hasattr(model_cfg, "quantization_config") and model_cfg.quantization_config is not None
    load_kwargs: dict[str, Any] = {
        "device_map": {"": 0},
        "low_cpu_mem_usage": True,
        "attn_implementation": "sdpa",
        "dtype": torch.bfloat16,
    }
    if not is_pre_quantized:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = AutoModelForMultimodalLM.from_pretrained(cfg.model_id, **load_kwargs)
    torch.cuda.empty_cache()

    # Keep embed_tokens/lm_head in BF16 (do NOT cast 262k vocab to FP32 on 16GB VRAM)
    model.config.use_cache = False
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    if cfg.resume_from:
        print(f"[stage1] Resuming LoRA adapter from {cfg.resume_from}...")
        model = PeftModel.from_pretrained(model, cfg.resume_from, is_trainable=True)
    else:
        lora_kwargs: dict[str, Any] = {
            "r": cfg.lora_r,
            "lora_alpha": cfg.lora_alpha,
            "lora_dropout": cfg.lora_dropout,
            "target_modules": cfg.lora_target_modules,
            "bias": "none",
            "task_type": "CAUSAL_LM",
        }
        if cfg.train_control_tokens:
            lora_kwargs["trainable_token_indices"] = tokens.control_ids

        lora_cfg = LoraConfig(**lora_kwargs)
        model = get_peft_model(model, lora_cfg)
    if cfg.train_control_tokens:
        attach_tied_control_logit_hook(model, tokens)
    model.print_trainable_parameters()

    alloc_gb = torch.cuda.memory_allocated(0) / (1024**3)
    print(f"[stage1] Model ready on cuda:0 | VRAM allocated={alloc_gb:.2f} GiB")
    return model


@torch.no_grad()
def evaluate(
    model,
    loader: DataLoader,
    tokens: DuplexTokens,
    device: torch.device,
    max_samples: int = 32,
) -> dict[str, float]:
    model.eval()
    totals = {"loss": [], "sil_acc": [], "ctrl_acc": [], "text_acc": []}
    for i, batch in enumerate(loader):
        if max_samples > 0 and i >= max_samples:
            break
        outputs = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            input_features=batch["input_features"].to(device, dtype=torch.bfloat16),
            input_features_mask=batch["input_features_mask"].to(device),
            use_cache=False,
        )
        _, m = compute_duplex_loss_and_metrics(
            outputs.logits,
            batch["labels"].to(device),
            batch["loss_weights"].to(device),
            tokens,
        )
        for k, v in m.items():
            if not math.isnan(v):
                totals[k].append(v)
    model.train()
    return {k: (float(np.mean(vs)) if vs else float("nan")) for k, vs in totals.items()}


def save_checkpoint(
    model,
    tokenizer,
    tokens: DuplexTokens,
    cfg: Stage1Config,
    out_dir: pathlib.Path,
    step: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    meta = {
        "step": step,
        "model_id": cfg.model_id,
        "control_tokens": {
            "sil_id": tokens.sil_id,
            "speak_id": tokens.speak_id,
            "bc_id": tokens.bc_id,
            "stop_id": tokens.stop_id,
            "audio_id": tokens.audio_id,
        },
        "max_ticks": cfg.max_ticks,
        "non_sil_loss_weight": cfg.non_sil_loss_weight,
        "dense_text": cfg.dense_text,
    }
    (out_dir / "duplex_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[stage1] Saved checkpoint to {out_dir}")


def run_stage1_training(cfg: Stage1Config) -> pathlib.Path:
    set_seed(cfg.seed)
    device = torch.device("cuda:0")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    tokens = DuplexTokens.from_tokenizer(tokenizer)

    train_ds = DuplexJsonlDataset(
        cfg.train_manifest,
        tokenizer,
        tokens,
        max_ticks=cfg.max_ticks,
        non_sil_loss_weight=cfg.non_sil_loss_weight,
        ctrl_loss_weight=cfg.ctrl_loss_weight,
        dense_text=cfg.dense_text,
        audio_augment=cfg.audio_augment,
    )
    val_ds = (
        DuplexJsonlDataset(
            cfg.val_manifest,
            tokenizer,
            tokens,
            max_ticks=cfg.max_ticks,
            non_sil_loss_weight=cfg.non_sil_loss_weight,
            ctrl_loss_weight=cfg.ctrl_loss_weight,
            dense_text=cfg.dense_text,
            audio_augment=False,
        )
        if cfg.val_manifest and pathlib.Path(cfg.val_manifest).exists()
        else None
    )

    collator = DuplexDataCollator(pad_token_id=tokenizer.pad_token_id or 0)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collator,
        drop_last=False,
    )
    val_loader = (
        DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collator)
        if val_ds is not None and len(val_ds) > 0
        else None
    )

    print(
        f"[stage1] Dataset loaded: train={len(train_ds)}, "
        f"val={len(val_ds) if val_ds is not None else 0}, max_ticks={cfg.max_ticks}"
    )

    model = load_qlora_model(cfg, tokens)
    model.train()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.AdamW8bit(
        trainable_params,
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / cfg.grad_accum_steps))
    total_steps = cfg.max_steps if cfg.max_steps > 0 else steps_per_epoch * cfg.epochs
    warmup_steps = max(1, int(total_steps * cfg.warmup_ratio))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    out_root = pathlib.Path(cfg.output_dir)
    global_step = 0
    accum_metrics: dict[str, list[float]] = {"loss": [], "sil_acc": [], "ctrl_acc": [], "text_acc": []}
    optimizer.zero_grad(set_to_none=True)
    t_step = time.perf_counter()

    print(f"[stage1] Starting training: total_steps={total_steps}, grad_accum={cfg.grad_accum_steps}")
    micro_step = 0
    done = False

    for epoch in range(cfg.epochs):
        if done:
            break
        for batch in train_loader:
            micro_step += 1
            # Strictly causal audio attention: mm_token_type_ids is intentionally omitted
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                input_features=batch["input_features"].to(device, dtype=torch.bfloat16),
                input_features_mask=batch["input_features_mask"].to(device),
                use_cache=False,
            )
            loss, metrics = compute_duplex_loss_and_metrics(
                outputs.logits,
                batch["labels"].to(device),
                batch["loss_weights"].to(device),
                tokens,
            )
            (loss / cfg.grad_accum_steps).backward()

            for k, v in metrics.items():
                if not math.isnan(v):
                    accum_metrics[k].append(v)

            if micro_step % cfg.grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % cfg.log_every == 0 or global_step == total_steps:
                    dt = time.perf_counter() - t_step
                    t_step = time.perf_counter()
                    peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3)
                    avg = {
                        k: (float(np.mean(vs)) if vs else float("nan"))
                        for k, vs in accum_metrics.items()
                    }
                    lr_now = scheduler.get_last_lr()[0]
                    print(
                        f"step {global_step:4d}/{total_steps} (ep {epoch+1}) | "
                        f"loss={avg['loss']:.4f} | sil={avg['sil_acc']:.2f} "
                        f"ctrl={avg['ctrl_acc']:.2f} txt={avg['text_acc']:.2f} | "
                        f"lr={lr_now:.2e} | {dt:.1f}s | peak_vram={peak_gb:.2f} GiB"
                    )
                accum_metrics = {k: [] for k in accum_metrics}

                if val_loader is not None and cfg.eval_every > 0 and global_step % cfg.eval_every == 0:
                    val_m = evaluate(model, val_loader, tokens, device, max_samples=cfg.max_eval_samples)
                    print(
                        f"  [val @ step {global_step}] loss={val_m['loss']:.4f} | "
                        f"sil={val_m['sil_acc']:.2f} ctrl={val_m['ctrl_acc']:.2f} txt={val_m['text_acc']:.2f}"
                    )

                if cfg.save_every > 0 and global_step % cfg.save_every == 0:
                    save_checkpoint(model, tokenizer, tokens, cfg, out_root / f"step_{global_step}", global_step)

                if global_step >= total_steps:
                    done = True
                    break

    final_dir = out_root / "final"
    save_checkpoint(model, tokenizer, tokens, cfg, final_dir, global_step)
    return final_dir
