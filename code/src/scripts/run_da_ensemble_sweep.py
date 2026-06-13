from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from da_video.metrics import pattern_correlation, rmse
from da_video.observation import SparseObservationOperator
from scripts.run_da_experiment import (
    load_openloop_model,
    make_loader,
    resolve_device,
    run_assimilated_rollout,
    run_openloop_rollout,
    seed_everything,
    split_sequence,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep latent ETKF ensemble size on a fixed checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="outputs/da_ensemble_sweep")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument("--eval-sequences", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--observation-kind", type=str, default="full", choices=["full", "masked", "lowres"])
    parser.add_argument("--observe-every", type=int, default=2)
    parser.add_argument("--mask-fraction", type=float, default=0.25)
    parser.add_argument("--downsample-size", type=int, default=16)
    parser.add_argument("--observation-noise", type=float, default=0.02)
    parser.add_argument("--ensemble-sizes", type=str, default="8,16,32,64,100,128,160,200")
    parser.add_argument("--latent-noise", type=float, default=0.03)
    parser.add_argument("--hidden-noise", type=float, default=0.01)
    parser.add_argument("--cell-noise", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    return parser.parse_args()


def aggregate(metrics: list[dict[str, float]]) -> dict[str, float]:
    keys = metrics[0].keys()
    return {key: float(sum(item[key] for item in metrics) / len(metrics)) for key in keys}


def parse_ensemble_sizes(spec: str) -> list[int]:
    values = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        values.append(int(part))
    if not values:
        raise ValueError("No ensemble sizes were provided.")
    return values


def plot_sweep(records: list[dict[str, float]], output_path: Path) -> None:
    sizes = [record["ensemble_size"] for record in records]
    open_rmse = [record["openloop_rmse"] for record in records]
    da_rmse = [record["da_rmse"] for record in records]
    open_pcc = [record["openloop_pcc"] for record in records]
    da_pcc = [record["da_pcc"] for record in records]
    runtime_ratio = [record["runtime_ratio"] for record in records]
    entropy = [record["entropy"] for record in records]
    relative_entropy = [record["relative_entropy"] for record in records]
    mutual_information = [record["mutual_information"] for record in records]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)

    axes[0, 0].plot(sizes, open_rmse, color="#7aa6c2", linewidth=2.2, marker="o", label="Open-loop")
    axes[0, 0].plot(sizes, da_rmse, color="#d98f5f", linewidth=2.2, marker="s", label="ETKF")
    axes[0, 0].set_title("RMSE vs Ensemble Size")
    axes[0, 0].set_xlabel("Ensemble size")
    axes[0, 0].set_ylabel("RMSE")
    axes[0, 0].grid(alpha=0.25)
    axes[0, 0].legend(frameon=False)

    axes[0, 1].plot(sizes, open_pcc, color="#7aa6c2", linewidth=2.2, marker="o", label="Open-loop")
    axes[0, 1].plot(sizes, da_pcc, color="#d98f5f", linewidth=2.2, marker="s", label="ETKF")
    axes[0, 1].set_title("PCC vs Ensemble Size")
    axes[0, 1].set_xlabel("Ensemble size")
    axes[0, 1].set_ylabel("PCC")
    axes[0, 1].grid(alpha=0.25)
    axes[0, 1].legend(frameon=False)

    axes[0, 2].plot(sizes, runtime_ratio, color="#4f6d7a", linewidth=2.2, marker="^")
    axes[0, 2].set_title("Runtime Ratio vs Ensemble Size")
    axes[0, 2].set_xlabel("Ensemble size")
    axes[0, 2].set_ylabel("DA / open-loop runtime")
    axes[0, 2].grid(alpha=0.25)

    axes[1, 0].plot(sizes, entropy, color="#365c8d", linewidth=2.2, marker="o")
    axes[1, 0].set_title("Entropy vs Ensemble Size")
    axes[1, 0].set_xlabel("Ensemble size")
    axes[1, 0].set_ylabel("Entropy")
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].plot(sizes, relative_entropy, color="#b24a3f", linewidth=2.2, marker="s")
    axes[1, 1].set_title("Relative Entropy vs Ensemble Size")
    axes[1, 1].set_xlabel("Ensemble size")
    axes[1, 1].set_ylabel("Relative entropy")
    axes[1, 1].grid(alpha=0.25)
    if all(value > 0 for value in relative_entropy):
        axes[1, 1].set_yscale("log")

    axes[1, 2].plot(sizes, mutual_information, color="#2e8b57", linewidth=2.2, marker="^")
    axes[1, 2].set_title("Mutual Information vs Ensemble Size")
    axes[1, 2].set_xlabel("Ensemble size")
    axes[1, 2].set_ylabel("Mutual information")
    axes[1, 2].grid(alpha=0.25)

    fig.suptitle("Effect of Ensemble Size on Latent ETKF", fontsize=16, y=1.02)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_deltas(records: list[dict[str, float]], output_path: Path) -> None:
    sizes = [record["ensemble_size"] for record in records]
    rmse_delta = [record["rmse_delta"] for record in records]
    pcc_delta = [record["pcc_delta"] for record in records]
    runtime_ratio = [record["runtime_ratio"] for record in records]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    axes[0].plot(sizes, rmse_delta, color="#365c8d", linewidth=2.2, marker="o")
    axes[0].axhline(0.0, color="#888888", linewidth=1.0, linestyle="--")
    axes[0].set_title("RMSE Delta vs Ensemble Size")
    axes[0].set_xlabel("Ensemble size")
    axes[0].set_ylabel("DA - open-loop RMSE")
    axes[0].grid(alpha=0.25)

    axes[1].plot(sizes, pcc_delta, color="#b24a3f", linewidth=2.2, marker="s")
    axes[1].axhline(0.0, color="#888888", linewidth=1.0, linestyle="--")
    axes[1].set_title("PCC Delta vs Ensemble Size")
    axes[1].set_xlabel("Ensemble size")
    axes[1].set_ylabel("DA - open-loop PCC")
    axes[1].grid(alpha=0.25)

    axes[2].plot(sizes, runtime_ratio, color="#2e8b57", linewidth=2.2, marker="^")
    axes[2].set_title("Runtime Ratio vs Ensemble Size")
    axes[2].set_xlabel("Ensemble size")
    axes[2].set_ylabel("DA / open-loop runtime")
    axes[2].grid(alpha=0.25)

    fig.suptitle("Quality-Speed Tradeoff Across Ensemble Sizes", fontsize=16, y=1.02)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    ensemble_sizes = parse_ensemble_sizes(args.ensemble_sizes)
    device = resolve_device(args.device)
    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, train_args = load_openloop_model(checkpoint_path, device=device)
    context_frames = train_args.get("context_frames", 10)
    pred_frames = train_args.get("pred_frames", 10)
    seq_len = train_args.get("seq_len", context_frames + pred_frames)
    image_size = train_args.get("image_size", 64)
    num_digits = train_args.get("num_digits", 2)

    loader = make_loader(
        data_root=args.data_root,
        split=args.split,
        num_sequences=args.eval_sequences,
        seq_len=seq_len,
        image_size=image_size,
        num_digits=num_digits,
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    batches = [batch.to(device=device, dtype=torch.float32) for batch in loader]

    operator = SparseObservationOperator(
        kind=args.observation_kind,
        image_size=image_size,
        observe_every=args.observe_every,
        noise_std=args.observation_noise,
        mask_fraction=args.mask_fraction,
        downsample_size=args.downsample_size,
        seed=args.seed,
    )

    open_metrics = []
    openloop_runtime = 0.0
    split_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for batch in batches:
        context, future = split_sequence(batch, context_frames=context_frames, pred_frames=pred_frames)
        split_batches.append((context, future))
        for sample_idx in range(context.shape[0]):
            context_sample = context[sample_idx : sample_idx + 1]
            future_sample = future[sample_idx : sample_idx + 1]
            start = time.perf_counter()
            open_pred = run_openloop_rollout(model, context_sample, pred_frames=pred_frames)
            openloop_runtime += time.perf_counter() - start
            open_metrics.append(
                {
                    "rmse": float(rmse(open_pred, future_sample).cpu()),
                    "pcc": float(pattern_correlation(open_pred, future_sample).cpu()),
                }
            )
    open_summary = aggregate(open_metrics)

    records = []
    sample_paths = {}
    for ensemble_size in ensemble_sizes:
        da_metrics = []
        da_runtime = 0.0
        saved_sample = False
        for context, future in split_batches:
            for sample_idx in range(context.shape[0]):
                context_sample = context[sample_idx : sample_idx + 1]
                future_sample = future[sample_idx : sample_idx + 1]
                start = time.perf_counter()
                da_result = run_assimilated_rollout(
                    model=model,
                    context=context_sample,
                    future=future_sample,
                    operator=operator,
                    ensemble_size=ensemble_size,
                    latent_noise=args.latent_noise,
                    hidden_noise=args.hidden_noise,
                    cell_noise=args.cell_noise,
                )
                da_runtime += time.perf_counter() - start
                da_metrics.append(
                    {
                        "rmse": float(rmse(da_result["pred_frames"], future_sample).cpu()),
                        "pcc": float(pattern_correlation(da_result["pred_frames"], future_sample).cpu()),
                        "entropy": float(da_result["entropy"]),
                        "relative_entropy": float(da_result["relative_entropy"]),
                        "mutual_information": float(da_result["mutual_information"]),
                        "innovation_norm": float(da_result["innovation_norm"]),
                        "spread": float(da_result["spread"]),
                        "observed_steps": float(da_result["observed_steps"]),
                    }
                )
                if not saved_sample and sample_idx == 0:
                    from scripts.run_da_experiment import save_comparison_grid

                    open_pred = run_openloop_rollout(model, context_sample, pred_frames=pred_frames)
                    sample_path = output_dir / f"comparison_predictions_ens{ensemble_size}.png"
                    save_comparison_grid(
                        context=context_sample.detach().cpu(),
                        future=future_sample.detach().cpu(),
                        openloop_pred=open_pred.detach().cpu(),
                        da_pred=da_result["pred_frames"].detach().cpu(),
                        operator=operator,
                        output_path=sample_path,
                    )
                    sample_paths[str(ensemble_size)] = str(sample_path)
                    saved_sample = True

        da_summary = aggregate(da_metrics)
        record = {
            "ensemble_size": ensemble_size,
            "openloop_rmse": open_summary["rmse"],
            "openloop_pcc": open_summary["pcc"],
            "da_rmse": da_summary["rmse"],
            "da_pcc": da_summary["pcc"],
            "entropy": da_summary["entropy"],
            "relative_entropy": da_summary["relative_entropy"],
            "mutual_information": da_summary["mutual_information"],
            "innovation_norm": da_summary["innovation_norm"],
            "spread": da_summary["spread"],
            "observed_steps": da_summary["observed_steps"],
            "rmse_delta": da_summary["rmse"] - open_summary["rmse"],
            "pcc_delta": da_summary["pcc"] - open_summary["pcc"],
            "runtime_ratio": da_runtime / max(openloop_runtime, 1e-8),
        }
        records.append(record)
        print(
            f"Ensemble {ensemble_size:>3d} | "
            f"open_rmse={record['openloop_rmse']:.4f} da_rmse={record['da_rmse']:.4f} "
            f"open_pcc={record['openloop_pcc']:.4f} da_pcc={record['da_pcc']:.4f} "
            f"runtime={record['runtime_ratio']:.3f}x"
        )

    metrics_payload = {
        "config": vars(args),
        "checkpoint": str(checkpoint_path),
        "records": records,
        "sample_paths": sample_paths,
    }
    metrics_path = output_dir / "ensemble_sweep_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    plot_sweep(records, output_dir / "ensemble_sweep_metrics.png")
    plot_deltas(records, output_dir / "ensemble_sweep_tradeoff.png")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
