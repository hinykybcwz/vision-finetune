#!/usr/bin/env python3
"""Unified CLI for train / evaluate / curves / predict.

Examples:
  python run_experiment.py train --config configs/v1.yaml --out outputs/v1
  python run_experiment.py train --config configs/v4.yaml --out outputs/v4_r4 --lora-r 4 --epochs 3
  python run_experiment.py eval --config configs/v1.yaml --ckpt outputs/v1/checkpoint_best.pth --out outputs/v1
  python run_experiment.py curves --metrics outputs/v1/metrics.json --out outputs/v1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.train import run as train_run  # noqa: E402
from src.evaluate import evaluate_split  # noqa: E402
from src.visualize import plot_curves  # noqa: E402


def load_config(path):
    try:
        import yaml
    except ImportError:
        raise SystemExit("PyYAML is required: pip install pyyaml")
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_p = subparsers.add_parser("train")
    train_p.add_argument("--config", required=True)
    train_p.add_argument("--out", required=True)
    train_p.add_argument("--data-root", default=None)
    train_p.add_argument("--splits-dir", default=str(ROOT / "splits"))
    train_p.add_argument("--epochs", type=int, default=None)
    train_p.add_argument("--seed", type=int, default=None)
    train_p.add_argument("--lora-r", type=int, default=None)
    train_p.add_argument("--resume", default=None)
    train_p.add_argument("--device", default=None)

    eval_p = subparsers.add_parser("eval")
    eval_p.add_argument("--config", required=True)
    eval_p.add_argument("--ckpt", required=True)
    eval_p.add_argument("--out", required=True)
    eval_p.add_argument("--split", default="test")
    eval_p.add_argument("--data-root", default=None)
    eval_p.add_argument("--splits-dir", default=str(ROOT / "splits"))

    curve_p = subparsers.add_parser("curves")
    curve_p.add_argument("--metrics", required=True)
    curve_p.add_argument("--out", required=True)

    args = parser.parse_args()

    if args.command == "train":
        config = load_config(args.config)
        if args.lora_r is not None:
            config.setdefault("lora", {})["r"] = args.lora_r
            config["name"] = config.get("name", "experiment") + "_r" + str(args.lora_r)
        args.output_dir = args.out
        train_run(args, config)
    elif args.command == "eval":
        config = load_config(args.config)
        evaluate_split(config, args.ckpt, args.split, args.data_root,
                       args.splits_dir, args.out)
    elif args.command == "curves":
        plot_curves(args.metrics, args.out)


if __name__ == "__main__":
    main()
