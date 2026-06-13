#!/usr/bin/env python3
"""Run this file to evaluate latent ETKF data assimilation.

Purpose:
Run the DA update on Moving-MNIST and report RMSE, PCC, entropy,
relative entropy, and mutual information. If the default checkpoint is
missing, the script first trains a small baseline checkpoint automatically.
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


def train_default_checkpoint(checkpoint: Path, device: str) -> None:
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    run_command(
        [
            sys.executable,
            "src/scripts/train_baseline.py",
            "--model",
            "openloop",
            "--epochs",
            "1",
            "--train-sequences",
            "32",
            "--val-sequences",
            "8",
            "--batch-size",
            "4",
            "--latent-dim",
            "32",
            "--hidden-dim",
            "32",
            "--output-dir",
            str(checkpoint.parent),
            "--device",
            device,
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the latent ETKF DA evaluation.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda", "auto"])
    parser.add_argument("--checkpoint", default="outputs/run_this_baseline/best_model.pt")
    parser.add_argument("--output-dir", default="outputs/run_this_data_assimilation")
    parser.add_argument("--eval-sequences", type=int, default=8)
    parser.add_argument("--ensemble-size", type=int, default=8)
    parser.add_argument("--no-train-if-missing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = ROOT / args.checkpoint
    print("Purpose: evaluate observation-feedback correction with latent ETKF.")
    if not checkpoint.exists():
        if args.no_train_if_missing:
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        print(f"Default checkpoint missing, so a small baseline will be trained first: {checkpoint}")
        train_default_checkpoint(checkpoint, args.device)

    run_command(
        [
            sys.executable,
            "src/scripts/run_da_experiment.py",
            "--checkpoint",
            str(checkpoint),
            "--eval-sequences",
            str(args.eval_sequences),
            "--ensemble-size",
            str(args.ensemble_size),
            "--latent-noise",
            "0.03",
            "--hidden-noise",
            "0.01",
            "--cell-noise",
            "0.01",
            "--output-dir",
            args.output_dir,
            "--device",
            args.device,
        ]
    )

    metrics = json.loads((ROOT / args.output_dir / "metrics.json").read_text(encoding="utf-8"))
    print("\nDA evaluation metrics")
    print(f"- Open-loop RMSE: {metrics['openloop']['rmse']:.6f}")
    print(f"- Open-loop PCC: {metrics['openloop']['pcc']:.6f}")
    print(f"- DA RMSE: {metrics['da']['rmse']:.6f}")
    print(f"- DA PCC: {metrics['da']['pcc']:.6f}")
    print(f"- Entropy: {metrics['da']['entropy']:.6f}")
    print(f"- Relative entropy: {metrics['da']['relative_entropy']:.6f}")
    print(f"- Mutual information: {metrics['da']['mutual_information']:.6f}")
    print(f"- Output folder: {ROOT / args.output_dir}")


if __name__ == "__main__":
    main()
