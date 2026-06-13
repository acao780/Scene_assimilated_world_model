#!/usr/bin/env python3
"""Run this file to test the ensemble-size tradeoff.

Purpose:
Run a small ETKF ensemble sweep and show how ensemble size changes RMSE,
PCC, information metrics, and runtime. If the default checkpoint is missing,
the script first trains a small baseline checkpoint automatically.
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
    parser = argparse.ArgumentParser(description="Run a small DA ensemble-size sweep.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda", "auto"])
    parser.add_argument("--checkpoint", default="outputs/run_this_baseline/best_model.pt")
    parser.add_argument("--output-dir", default="outputs/run_this_ensemble_sweep")
    parser.add_argument("--eval-sequences", type=int, default=4)
    parser.add_argument("--ensemble-sizes", default="4,8")
    parser.add_argument("--no-train-if-missing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = ROOT / args.checkpoint
    print("Purpose: measure the ETKF quality-speed tradeoff across ensemble sizes.")
    if not checkpoint.exists():
        if args.no_train_if_missing:
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        print(f"Default checkpoint missing, so a small baseline will be trained first: {checkpoint}")
        train_default_checkpoint(checkpoint, args.device)

    run_command(
        [
            sys.executable,
            "src/scripts/run_da_ensemble_sweep.py",
            "--checkpoint",
            str(checkpoint),
            "--eval-sequences",
            str(args.eval_sequences),
            "--ensemble-sizes",
            args.ensemble_sizes,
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

    metrics_path = ROOT / args.output_dir / "ensemble_sweep_metrics.json"
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    print("\nEnsemble sweep summary")
    print("size | DA RMSE | DA PCC | relative entropy | mutual information | runtime")
    for record in payload["records"]:
        print(
            f"{int(record['ensemble_size']):>4} | "
            f"{record['da_rmse']:.6f} | "
            f"{record['da_pcc']:.6f} | "
            f"{record['relative_entropy']:.6f} | "
            f"{record['mutual_information']:.6f} | "
            f"{record['runtime_ratio']:.3f}x"
        )
    print(f"\nOutput folder: {ROOT / args.output_dir}")


if __name__ == "__main__":
    main()
