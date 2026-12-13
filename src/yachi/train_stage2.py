"""Stage 2 (Method C) Trainer: ResidualHiddenProjector (+ optional Talker LoRA) on RX 9070 XT.

Trains the zero-initialized residual hidden projector (`3840 -> 1024`) on cached Gemma 4 hidden
states against Qwen3-TTS's 12.5 Hz Dual-Track targets. Only Qwen3-TTS 0.6B + Projector are loaded
on GPU (~4-5 GiB VRAM), enabling fast local iteration on RX 9070 XT.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import pathlib
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from yachi.projector import ResidualHiddenProjector
from yachi.talker import FastQwen3Talker


@dataclass
class Stage2Config:
    talker_model_id: str = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
    speaker: str = "ono_anna"
    language: str = "japanese"
    train_cache: str = "data/stage2_cache/train.pt"
    val_cache: str = "data/stage2_cache/val.pt"
    output_dir: str = "checkpoints/yachi_stage2_projector"

    thinker_dim: int = 3840
    bottleneck_dim: int = 1024
    init_gate: float = 0.0
    use_talker_lora: bool = False
    talker_lora_r: int = 8
    talker_lora_alpha: int = 16

    epochs: int = 10
    max_steps: int = -1
    grad_accum_steps: int = 4
    learning_rate: float = 3.0e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    seed: int = 42
    log_every: int = 1

    @classmethod
    def from_yaml(cls, path: str | pathlib.Path) -> "Stage2Config":
        data = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8")) or {}
        return cls(**data)


def _compute_turn_loss(
    talker_engine: FastQwen3Talker,
    projector: ResidualHiddenProjector,
    item: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    """Teacher-forced Dual-Track forward pass for one cached turn with ResidualHiddenProjector."""
    talker = talker_engine.talker
    cp_embeds = talker_engine.code_predictor.model.get_input_embeddings()
    dtype = talker_engine.dtype

    qwen_ids = item["qwen_text_ids"].to(device)  # (L_txt,)
    target_codes = item["target_codes"].to(device=device, dtype=torch.long)  # (16, L_cod)
    gemma_h = item["gemma_hiddens"].to(device=device, dtype=dtype)  # (L_cod, 3840)

    L_cod = target_codes.shape[1]
    L_txt = qwen_ids.shape[0]
    if L_cod < 1 or L_txt < 1:
        zero = projector.gate.sum() * 0.0
        return zero, 0.0

    # 1) Build Dual-Track text sequence of length (L_cod + 1): [text_0..text_{L_txt-1}, tts_eos, tts_pad...]
    with torch.no_grad():
        text_embeds = talker.text_projection(talker.get_text_embeddings()(qwen_ids.unsqueeze(0)))[0]  # (L_txt, D)
        tts_eos = talker_engine._tts_eos_embed[0]  # (1, D)
        tts_pad = talker_engine._tts_pad_embed[0]  # (1, D)
        text_stream = torch.cat([text_embeds, tts_eos], dim=0)  # (L_txt + 1, D)
        seq_len_turn = L_cod + 1
        if text_stream.shape[0] < seq_len_turn:
            pad_n = seq_len_turn - text_stream.shape[0]
            text_stream = torch.cat([text_stream, tts_pad.expand(pad_n, -1)], dim=0)
        else:
            text_stream = text_stream[:seq_len_turn]

        # 2) Build codec input sequence of length (L_cod + 1): [codec_bos, sum(codes_0), ..., sum(codes_{L_cod-1})]
        codec_bos = talker_engine._codec_bos_embed[0]  # (1, D)
        c0_embs = talker.get_input_embeddings()(target_codes[0])  # (L_cod, D)
        sub_sum = c0_embs
        for q in range(target_codes.shape[0] - 1):
            sub_sum = sub_sum + cp_embeds[q](target_codes[q + 1])
        codec_stream = torch.cat([codec_bos, sub_sum], dim=0)  # (L_cod + 1, D)

        prefix = talker_engine._prefix_embeds  # (1, P, D)
        P = prefix.shape[1]

    # 3) Project Gemma 4 hidden states (pad last EOS step with final hidden state)
    gemma_h_full = torch.cat([gemma_h, gemma_h[-1:]], dim=0)  # (L_cod + 1, 3840)
    res_stream = projector(gemma_h_full)  # (L_cod + 1, D)

    turn_embeds = (text_stream + codec_stream + res_stream).unsqueeze(0)  # (1, L_cod + 1, D)
    full_embeds = torch.cat([prefix, turn_embeds], dim=1)  # (1, P + L_cod + 1, D)
    total_len = full_embeds.shape[1]
    pos_3d = torch.arange(total_len, device=device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)

    outputs = talker.model(
        inputs_embeds=full_embeds,
        position_ids=pos_3d,
        use_cache=False,
    )
    turn_hidden = outputs.last_hidden_state[:, P:, :]  # (1, L_cod + 1, D)
    logits = talker.codec_head(turn_hidden)[0]  # (L_cod + 1, vocab_size)

    # Targets: [code0_0, code0_1, ..., code0_{L_cod-1}, codec_eos]
    eos_tok = torch.tensor([talker_engine._codec_eos_id], device=device, dtype=torch.long)
    targets = torch.cat([target_codes[0], eos_tok], dim=0)  # (L_cod + 1,)

    loss = F.cross_entropy(logits.float(), targets)
    with torch.no_grad():
        acc = float((logits.argmax(dim=-1) == targets).float().mean().item())
    return loss, acc


def run_stage2_training(cfg: Stage2Config) -> pathlib.Path:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats(0)
    device = torch.device("cuda:0")

    train_items = torch.load(cfg.train_cache, map_location="cpu", weights_only=True)
    val_items = (
        torch.load(cfg.val_cache, map_location="cpu", weights_only=True)
        if cfg.val_cache and pathlib.Path(cfg.val_cache).exists()
        else []
    )
    print(f"[stage2] Loaded cached turns: train={len(train_items)}, val={len(val_items)}")

    talker_engine = FastQwen3Talker(
        model_id=cfg.talker_model_id,
        device="cuda:0",
        dtype=torch.bfloat16,
        speaker=cfg.speaker,
        language=cfg.language,
        compile_code_predictor=False,
    )
    # Freeze Talker base weights (only train ResidualHiddenProjector unless talker LoRA requested)
    for p in talker_engine.model.parameters():
        p.requires_grad = False

    projector = ResidualHiddenProjector(
        thinker_dim=cfg.thinker_dim,
        talker_dim=int(talker_engine.talker_config.hidden_size),
        bottleneck_dim=cfg.bottleneck_dim,
        init_gate=cfg.init_gate,
    ).to(device=device, dtype=torch.bfloat16)
    projector.train()

    n_params = sum(p.numel() for p in projector.parameters() if p.requires_grad)
    print(f"[stage2] Trainable ResidualHiddenProjector params: {n_params:,}")

    optimizer = torch.optim.AdamW(
        projector.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    steps_per_epoch = max(1, math.ceil(len(train_items) / cfg.grad_accum_steps))
    total_steps = cfg.max_steps if cfg.max_steps > 0 else steps_per_epoch * cfg.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_steps), eta_min=cfg.learning_rate * 0.05
    )

    def _eval_val() -> tuple[float, float]:
        if not val_items:
            return float("nan"), float("nan")
        projector.eval()
        v_losses, v_accs = [], []
        with torch.inference_mode():
            for it in val_items:
                vl, va = _compute_turn_loss(talker_engine, projector, it, device)
                v_losses.append(float(vl.item()))
                v_accs.append(va)
        projector.train()
        return float(np.mean(v_losses)), float(np.mean(v_accs))

    if val_items:
        v0_loss, v0_acc = _eval_val()
        print(f"  [val @ step    0] loss={v0_loss:.4f} | c0_acc={v0_acc:.4f} | gate={float(torch.tanh(projector.gate.detach()).item()):+.4f}")

    global_step = 0
    micro = 0
    acc_losses: list[float] = []
    acc_accs: list[float] = []
    best_val = float("inf")
    out_dir = pathlib.Path(cfg.output_dir) / "projector"
    optimizer.zero_grad(set_to_none=True)
    t_step = time.perf_counter()

    for epoch in range(cfg.epochs):
        indices = list(range(len(train_items)))
        random.shuffle(indices)
        for idx in indices:
            micro += 1
            loss, acc = _compute_turn_loss(talker_engine, projector, train_items[idx], device)
            (loss / cfg.grad_accum_steps).backward()
            acc_losses.append(float(loss.detach().item()))
            acc_accs.append(acc)

            if micro % cfg.grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(projector.parameters(), cfg.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % cfg.log_every == 0 or global_step == total_steps:
                    dt = time.perf_counter() - t_step
                    t_step = time.perf_counter()
                    gate_val = float(torch.tanh(projector.gate.detach()).item())
                    peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3)
                    lr_now = scheduler.get_last_lr()[0]
                    print(
                        f"step {global_step:4d}/{total_steps} (ep {epoch+1}) | "
                        f"loss={np.mean(acc_losses):.4f} | c0_acc={np.mean(acc_accs):.4f} | "
                        f"gate={gate_val:+.4f} | lr={lr_now:.2e} | {dt:.1f}s | peak_vram={peak_gb:.2f} GiB"
                    )
                acc_losses.clear()
                acc_accs.clear()

                if global_step >= total_steps:
                    break

        if val_items:
            v_loss, v_acc = _eval_val()
            gate_val = float(torch.tanh(projector.gate.detach()).item())
            print(f"  [val @ ep {epoch+1:2d} / step {global_step:4d}] loss={v_loss:.4f} | c0_acc={v_acc:.4f} | gate={gate_val:+.4f}")
            if v_loss < best_val:
                best_val = v_loss
                projector.save_pretrained(out_dir)
                print(f"[stage2] Saved new best ResidualHiddenProjector to {out_dir} (val_loss={best_val:.4f})")

        if global_step >= total_steps:
            break

    if not val_items or not out_dir.exists():
        projector.save_pretrained(out_dir)
        print(f"[stage2] Saved ResidualHiddenProjector to {out_dir}")
    return out_dir
