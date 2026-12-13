#!/usr/bin/env python3
"""CLI entrypoint for Yachi-12B Stage 1 (Gemma 4 12B Full-Duplex QLoRA)."""

from __future__ import annotations

import argparse
import pathlib

from yachi.train_stage1 import Stage1Config, run_stage1_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Yachi-12B Stage 1 QLoRA on RX 9070 XT")
    parser.add_argument(
        "--config",
        type=pathlib.Path,
        default=pathlib.Path("configs/stage1_rx9070xt.yaml"),
    )
    parser.add_argument("--train-manifest", type=str, default=None)
    parser.add_argument("--val-manifest", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--max-ticks", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--ctrl-loss-weight", type=float, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--resume-from", type=str, default=None)
    args = parser.parse_args()

    cfg = Stage1Config.from_yaml(args.config)
    if args.train_manifest is not None:
        cfg.train_manifest = args.train_manifest
    if args.val_manifest is not None:
        cfg.val_manifest = args.val_manifest
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.grad_accum_steps is not None:
        cfg.grad_accum_steps = args.grad_accum_steps
    if args.max_ticks is not None:
        cfg.max_ticks = args.max_ticks
    if args.lr is not None:
        cfg.learning_rate = args.lr
    if args.ctrl_loss_weight is not None:
        cfg.ctrl_loss_weight = args.ctrl_loss_weight
    if args.eval_every is not None:
        cfg.eval_every = args.eval_every
    if args.save_every is not None:
        cfg.save_every = args.save_every
    if args.resume_from is not None:
        cfg.resume_from = args.resume_from

    run_stage1_training(cfg)


if __name__ == "__main__":
    main()
