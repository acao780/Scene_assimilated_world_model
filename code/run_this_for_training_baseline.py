#!/usr/bin/env python3
"""Run this file to train the lightweight Moving-MNIST baseline.

Purpose:
Train the open-loop latent video predictor used as the forecast model before
data assimilation. This is a small default run, not the full paper-scale run.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run_command(command: list[str]) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    print("\n$ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Moving-MNIST baseline.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda", "auto"])
    parser.add_argument("--output-dir", default="outputs/run_this_baseline")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-sequences", type=int, default=64)
    parser.add_argument("--val-sequences", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("Purpose: train the forecast model used by the DA experiment.")
    run_command(
        [
            sys.executable,
            "src/scripts/train_baseline.py",
            "--model",
            "openloop",
            "--epochs",
            str(args.epochs),
            "--train-sequences",
            str(args.train_sequences),
            "--val-sequences",
            str(args.val_sequences),
            "--batch-size",
            str(args.batch_size),
            "--latent-dim",
            str(args.latent_dim),
            "--hidden-dim",
            str(args.hidden_dim),
            "--output-dir",
            args.output_dir,
            "--device",
            args.device,
        ]
    )
    metrics_path = ROOT / args.output_dir / "metrics.json"
    if metrics_path.exists():
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        final_epoch = payload["history"][-1]
        print("\nFinal validation metrics")
        print(f"- Loss: {final_epoch['val']['loss']:.6f}")
        print(f"- RMSE: {final_epoch['val']['rmse']:.6f}")
        print(f"- PCC: {final_epoch['val']['pcc']:.6f}")
    print(f"\nCheckpoint: {ROOT / args.output_dir / 'best_model.pt'}")


if __name__ == "__main__":
    main()
