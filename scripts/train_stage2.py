#!/usr/bin/env python3
"""CLI entrypoint for Stage 2 (Method C ResidualHiddenProjector) training on RX 9070 XT."""

from __future__ import annotations

import argparse
import pathlib

from yachi.train_stage2 import Stage2Config, run_stage2_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 2 ResidualHiddenProjector")
    parser.add_argument("--config", type=pathlib.Path, default=pathlib.Path("configs/stage2_rx9070xt.yaml"))
    parser.add_argument("--train-cache", type=str, default=None)
    parser.add_argument("--val-cache", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = Stage2Config.from_yaml(args.config)
    if args.train_cache is not None:
        cfg.train_cache = args.train_cache
    if args.val_cache is not None:
        cfg.val_cache = args.val_cache
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.epochs is not None:
        cfg.epochs = args.epochs

    run_stage2_training(cfg)


if __name__ == "__main__":
    main()
