#!/usr/bin/env python3
"""Run this file to verify the packaged project end to end.

Purpose:
1. check that the Python source files compile;
2. train a tiny Moving-MNIST open-loop baseline;
3. run a tiny latent ETKF data-assimilation evaluation;
4. print the key RMSE, PCC, entropy, relative entropy, and mutual-information metrics.

This is the recommended one-command verification entry point for graders/users.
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


def print_metrics(metrics_path: Path) -> None:
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    openloop = payload["openloop"]
    da = payload["da"]
    comparison = payload["comparison"]
    print("\nVerification metrics")
    print(f"- Open-loop RMSE: {openloop['rmse']:.6f}")
    print(f"- Open-loop PCC: {openloop['pcc']:.6f}")
    print(f"- DA RMSE: {da['rmse']:.6f}")
    print(f"- DA PCC: {da['pcc']:.6f}")
    print(f"- DA entropy: {da['entropy']:.6f}")
    print(f"- DA relative entropy: {da['relative_entropy']:.6f}")
    print(f"- DA mutual information: {da['mutual_information']:.6f}")
    print(f"- Runtime ratio: {comparison['runtime_ratio']:.4f}x")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="One-command package verification.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda", "auto"])
    parser.add_argument("--output-dir", default="outputs/run_this_full_verification")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    baseline_dir = output_dir / "baseline"
    da_dir = output_dir / "data_assimilation"

    print("Purpose: full local verification of the submitted code package.")
    run_command([sys.executable, "-m", "compileall", "src/da_video", "src/rgda_pipeline", "src/scripts"])
    run_command(
        [
            sys.executable,
            "src/scripts/train_baseline.py",
            "--model",
            "openloop",
            "--epochs",
            "1",
            "--train-sequences",
            "8",
            "--val-sequences",
            "4",
            "--batch-size",
            "2",
            "--latent-dim",
            "16",
            "--hidden-dim",
            "16",
            "--output-dir",
            str(baseline_dir),
            "--device",
            args.device,
        ]
    )
    run_command(
        [
            sys.executable,
            "src/scripts/run_da_experiment.py",
            "--checkpoint",
            str(baseline_dir / "best_model.pt"),
            "--eval-sequences",
            "2",
            "--ensemble-size",
            "4",
            "--latent-noise",
            "0.03",
            "--hidden-noise",
            "0.01",
            "--cell-noise",
            "0.01",
            "--output-dir",
            str(da_dir),
            "--device",
            args.device,
        ]
    )
    print_metrics(ROOT / da_dir / "metrics.json")
    print(f"\nDone. Outputs are in: {ROOT / output_dir}")


if __name__ == "__main__":
    main()
