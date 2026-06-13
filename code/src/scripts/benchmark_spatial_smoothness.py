#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_BENCHMARK_DEPS = PROJECT_ROOT / ".local-tools" / "benchmark_deps"

try:
    import cv2
except ImportError as initial_exc:  # pragma: no cover - environment guard
    if LOCAL_BENCHMARK_DEPS.exists():
        sys.path.insert(0, str(LOCAL_BENCHMARK_DEPS))
        try:
            import cv2
        except ImportError as fallback_exc:
            raise SystemExit(
                "OpenCV is required for video metrics. Install it with:\n"
                "  python3 -m pip install --target .local-tools/benchmark_deps opencv-python-headless"
            ) from fallback_exc
    else:
        raise SystemExit(
            "OpenCV is required for video metrics. Install it with:\n"
            "  python3 -m pip install --target .local-tools/benchmark_deps opencv-python-headless"
        ) from initial_exc

import numpy as np


DEFAULT_VIDEO_SPECS = [
    "rgda_smoke:no_retrieved_observation:"
    "outputs/remote_rgda_smoke_results/full_pipeline/baseline_wan/wan_baseline.mp4",
    "rgda_smoke:retrieved_observation:"
    "outputs/remote_rgda_smoke_results/full_pipeline/video_as_prompt/vap_result.mp4",
]


@dataclass(frozen=True)
class VideoSpec:
    case: str
    variant: str
    path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark spatial consistency and physical smoothness for RGDA video artifacts, "
            "with an optional Moving-MNIST ensemble ablation summary."
        )
    )
    parser.add_argument(
        "--video",
        action="append",
        default=[],
        help="Video spec in the form case:variant:path. Defaults to the saved RGDA smoke ablation.",
    )
    parser.add_argument(
        "--da-ensemble-metrics",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "server_da_result" / "ensemble_sweep_metrics.json",
        help="Existing ensemble sweep JSON used for the controlled DA ablation.",
    )
    parser.add_argument(
        "--run-manifest",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "remote_rgda_smoke_results" / "full_pipeline" / "run_manifest.json",
        help="Manifest with runtime information for the default video ablation.",
    )
    parser.add_argument(
        "--qualitative-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "qualitative_comparisons",
        help="Root containing per-case Wan baseline vs VAP comparison folders.",
    )
    parser.add_argument(
        "--rgda-openvid-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "rgda_openvid_runs",
        help="Root containing automated RGDA OpenVid runs with baseline_wan and video_as_prompt folders.",
    )
    parser.add_argument(
        "--no-discover-qualitative",
        action="store_true",
        help="Only use --video specs or the small smoke default; do not scan saved comparison folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "spatial_smoothness_benchmark",
    )
    parser.add_argument("--resize-width", type=int, default=256)
    parser.add_argument("--max-frames", type=int, default=96)
    return parser.parse_args()


def parse_video_spec(spec: str) -> VideoSpec:
    parts = spec.split(":", 2)
    if len(parts) != 3:
        raise ValueError(f"Expected case:variant:path, got {spec!r}")
    case, variant, path = parts
    video_path = Path(path)
    if not video_path.is_absolute():
        video_path = PROJECT_ROOT / video_path
    return VideoSpec(case=case, variant=variant, path=video_path)


def discover_qualitative_specs(root: Path) -> list[VideoSpec]:
    if not root.exists():
        return []

    specs: list[VideoSpec] = []
    for run_manifest in sorted(root.glob("*/run_manifest.json")):
        run_dir = run_manifest.parent
        baseline_path = run_dir / "wan22_baseline" / "wan22_baseline.mp4"
        ours_path = run_dir / "ours_vap" / "ours_vap.mp4"
        if not baseline_path.exists() or not ours_path.exists():
            continue
        try:
            payload = json.loads(run_manifest.read_text(encoding="utf-8"))
            case = payload.get("prompt") or run_dir.name
        except json.JSONDecodeError:
            case = run_dir.name
        specs.append(VideoSpec(case=case, variant="no_retrieved_observation", path=baseline_path))
        specs.append(VideoSpec(case=case, variant="retrieved_observation", path=ours_path))
    return specs


def _case_from_manifest(manifest_path: Path, fallback: str) -> str:
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return fallback
    prompt = payload.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt.strip()
    return fallback


def discover_rgda_openvid_specs(root: Path) -> list[VideoSpec]:
    if not root.exists():
        return []

    specs: list[VideoSpec] = []
    for run_manifest in sorted(root.glob("*/run_manifest.json")):
        run_dir = run_manifest.parent
        baseline_path = run_dir / "baseline_wan" / "wan_baseline.mp4"
        ours_path = run_dir / "video_as_prompt" / "vap_result.mp4"
        if not baseline_path.exists() or not ours_path.exists():
            continue
        case = _case_from_manifest(run_manifest, run_dir.name)
        if "smoke" in run_dir.name.lower():
            case = f"rgda_openvid_smoke: {case}"
        specs.append(VideoSpec(case=case, variant="no_retrieved_observation", path=baseline_path))
        specs.append(VideoSpec(case=case, variant="retrieved_observation", path=ours_path))
    return specs


def is_smoke_case(case: str) -> bool:
    return "smoke" in case.lower()


def load_frames(path: Path, resize_width: int, max_frames: int) -> tuple[np.ndarray, dict[str, Any]]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")

    source_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    frames: list[np.ndarray] = []
    while len(frames) < max_frames:
        ok, frame_bgr = capture.read()
        if not ok:
            break
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if resize_width > 0 and frame_rgb.shape[1] != resize_width:
            scale = resize_width / frame_rgb.shape[1]
            target_height = max(1, int(round(frame_rgb.shape[0] * scale)))
            frame_rgb = cv2.resize(frame_rgb, (resize_width, target_height), interpolation=cv2.INTER_AREA)
        frames.append(frame_rgb.astype(np.float32) / 255.0)
    capture.release()

    if not frames:
        raise ValueError(f"No frames decoded from {path}")

    metadata = {
        "source_frame_count": source_frame_count,
        "source_fps": source_fps,
        "source_width": source_width,
        "source_height": source_height,
        "used_frames": len(frames),
        "metric_width": int(frames[0].shape[1]),
        "metric_height": int(frames[0].shape[0]),
    }
    return np.stack(frames, axis=0), metadata


def rgb_to_gray(frames: np.ndarray) -> np.ndarray:
    return 0.299 * frames[..., 0] + 0.587 * frames[..., 1] + 0.114 * frames[..., 2]


def global_ssim(a: np.ndarray, b: np.ndarray) -> float:
    c1 = 0.01**2
    c2 = 0.03**2
    mu_a = float(a.mean())
    mu_b = float(b.mean())
    var_a = float(a.var())
    var_b = float(b.var())
    cov = float(((a - mu_a) * (b - mu_b)).mean())
    numerator = (2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)
    denominator = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
    return float(numerator / max(denominator, 1e-12))


def edge_iou(a: np.ndarray, b: np.ndarray) -> float:
    a_edges = cv2.Canny((a * 255.0).astype(np.uint8), 80, 160) > 0
    b_edges = cv2.Canny((b * 255.0).astype(np.uint8), 80, 160) > 0
    union = np.logical_or(a_edges, b_edges).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a_edges, b_edges).sum() / union)


def phase_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    shift, response = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32))
    return float(shift[0]), float(shift[1]), float(response)


def mean_or_zero(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def coefficient_of_variation(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(values.std() / max(abs(float(values.mean())), 1e-8))


def optical_flow_metrics(gray: np.ndarray) -> dict[str, float]:
    if gray.shape[0] < 2:
        return {
            "flow_magnitude_mean": 0.0,
            "flow_acceleration_l2_mean": 0.0,
            "flow_acceleration_over_speed": 0.0,
            "flow_jerk_l2_mean": 0.0,
            "warp_error_mean": 0.0,
        }

    gray_u8 = [(frame * 255.0).astype(np.uint8) for frame in gray]
    flows: list[np.ndarray] = []
    warp_errors: list[float] = []
    for idx in range(len(gray_u8) - 1):
        prev = gray_u8[idx]
        nxt = gray_u8[idx + 1]
        flow = cv2.calcOpticalFlowFarneback(prev, nxt, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        flows.append(flow.astype(np.float32))

        h, w = prev.shape
        grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        map_x = grid_x + flow[..., 0]
        map_y = grid_y + flow[..., 1]
        warped_next = cv2.remap(
            gray[idx + 1].astype(np.float32),
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        warp_errors.append(float(np.mean(np.abs(gray[idx] - warped_next))))

    flow_stack = np.stack(flows, axis=0)
    flow_magnitude = np.sqrt(np.sum(flow_stack**2, axis=-1))
    flow_magnitude_mean = float(flow_magnitude.mean())

    if len(flows) >= 2:
        flow_accel = np.diff(flow_stack, axis=0)
        flow_accel_l2 = np.sqrt(np.sum(flow_accel**2, axis=-1))
        flow_accel_l2_mean = float(flow_accel_l2.mean())
    else:
        flow_accel_l2_mean = 0.0

    if len(flows) >= 3:
        flow_jerk = np.diff(flow_stack, n=2, axis=0)
        flow_jerk_l2 = np.sqrt(np.sum(flow_jerk**2, axis=-1))
        flow_jerk_l2_mean = float(flow_jerk_l2.mean())
    else:
        flow_jerk_l2_mean = 0.0

    return {
        "flow_magnitude_mean": flow_magnitude_mean,
        "flow_acceleration_l2_mean": flow_accel_l2_mean,
        "flow_acceleration_over_speed": float(flow_accel_l2_mean / max(flow_magnitude_mean, 1e-8)),
        "flow_jerk_l2_mean": flow_jerk_l2_mean,
        "warp_error_mean": mean_or_zero(warp_errors),
    }


def find_runtime_seconds(spec: VideoSpec, fallback_manifest: Path | None = None) -> float | None:
    candidate_manifests: list[Path] = []
    for parent in spec.path.parents:
        candidate = parent / "run_manifest.json"
        if candidate.exists():
            candidate_manifests.append(candidate)
            break
    if fallback_manifest is not None and fallback_manifest.exists():
        candidate_manifests.append(fallback_manifest)

    if spec.variant == "no_retrieved_observation":
        keys = ["baseline_wan22", "baseline_wan"]
    elif spec.variant == "retrieved_observation":
        keys = ["ours_vap", "video_as_prompt"]
    else:
        keys = []

    for manifest in candidate_manifests:
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        for key in keys:
            value = payload.get(key)
            if not isinstance(value, dict):
                continue
            if "elapsed_seconds" in value:
                return float(value["elapsed_seconds"])
            if "elapsed_seconds" in value.get("metadata", {}):
                return float(value["metadata"]["elapsed_seconds"])
    return None


def benchmark_video(
    spec: VideoSpec,
    resize_width: int,
    max_frames: int,
    fallback_manifest: Path | None,
) -> dict[str, Any]:
    frames, metadata = load_frames(spec.path, resize_width=resize_width, max_frames=max_frames)
    gray = rgb_to_gray(frames)
    anchor = gray[0]

    anchor_mse_values = [float(np.mean((gray[idx] - anchor) ** 2)) for idx in range(1, len(gray))]
    anchor_ssim_values = [global_ssim(anchor, gray[idx]) for idx in range(1, len(gray))]
    edge_iou_values = [edge_iou(anchor, gray[idx]) for idx in range(1, len(gray))]
    drift_values = []
    drift_responses = []
    for idx in range(1, len(gray)):
        shift_x, shift_y, response = phase_shift(anchor, gray[idx])
        drift_values.append(math.hypot(shift_x, shift_y))
        drift_responses.append(response)

    pair_shift_values = []
    for idx in range(len(gray) - 1):
        shift_x, shift_y, _ = phase_shift(gray[idx], gray[idx + 1])
        pair_shift_values.append((shift_x, shift_y))
    if len(pair_shift_values) >= 2:
        pair_shift_array = np.asarray(pair_shift_values, dtype=np.float32)
        pair_accel = np.diff(pair_shift_array, axis=0)
        global_translation_accel = float(np.sqrt(np.sum(pair_accel**2, axis=1)).mean())
    else:
        global_translation_accel = 0.0

    motion_energy = np.mean(np.abs(np.diff(gray, axis=0)), axis=(1, 2)) if len(gray) > 1 else np.array([])
    temporal_accel = np.abs(np.diff(motion_energy)) if motion_energy.size >= 2 else np.array([])
    sharpness_values = [
        float(cv2.Laplacian((frame * 255.0).astype(np.uint8), cv2.CV_64F).var()) for frame in gray
    ]
    flow_payload = optical_flow_metrics(gray)

    metric = {
        "case": spec.case,
        "variant": spec.variant,
        "path": str(spec.path),
        **metadata,
        "runtime_seconds": find_runtime_seconds(spec, fallback_manifest=fallback_manifest),
        "anchor_mse_mean": mean_or_zero(anchor_mse_values),
        "anchor_ssim_mean": mean_or_zero(anchor_ssim_values),
        "edge_iou_to_anchor_mean": mean_or_zero(edge_iou_values),
        "global_drift_resized_px_mean": mean_or_zero(drift_values),
        "global_drift_phase_response_mean": mean_or_zero(drift_responses),
        "global_translation_accel_resized_px_mean": global_translation_accel,
        "motion_energy_mean_abs_frame_delta": float(motion_energy.mean()) if motion_energy.size else 0.0,
        "motion_energy_cv": coefficient_of_variation(motion_energy),
        "temporal_accel_mean_abs_delta": float(temporal_accel.mean()) if temporal_accel.size else 0.0,
        "laplacian_sharpness_mean": mean_or_zero(sharpness_values),
        **flow_payload,
    }
    return metric


def summarize_video_ablation(video_metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_case: dict[str, dict[str, dict[str, Any]]] = {}
    for metric in video_metrics:
        by_case.setdefault(metric["case"], {})[metric["variant"]] = metric

    comparisons = []
    for case, variants in sorted(by_case.items()):
        baseline = variants.get("no_retrieved_observation")
        ours = variants.get("retrieved_observation")
        if not baseline or not ours:
            continue
        comparisons.append(
            {
                "case": case,
                "ablation": "retrieved observation on vs off",
                "anchor_ssim_delta": ours["anchor_ssim_mean"] - baseline["anchor_ssim_mean"],
                "edge_iou_delta": ours["edge_iou_to_anchor_mean"] - baseline["edge_iou_to_anchor_mean"],
                "drift_px_delta": ours["global_drift_resized_px_mean"] - baseline["global_drift_resized_px_mean"],
                "flow_accel_over_speed_delta": ours["flow_acceleration_over_speed"]
                - baseline["flow_acceleration_over_speed"],
                "warp_error_delta": ours["warp_error_mean"] - baseline["warp_error_mean"],
                "motion_energy_delta": ours["motion_energy_mean_abs_frame_delta"]
                - baseline["motion_energy_mean_abs_frame_delta"],
                "runtime_ratio": (
                    ours["runtime_seconds"] / baseline["runtime_seconds"]
                    if ours.get("runtime_seconds") and baseline.get("runtime_seconds")
                    else None
                ),
            }
        )
    return comparisons


def aggregate_video_ablation(
    video_ablation: list[dict[str, Any]],
    *,
    exclude_cases: set[str] | None = None,
) -> dict[str, Any] | None:
    filtered = [item for item in video_ablation if item["case"] not in (exclude_cases or set())]
    if not filtered:
        return None
    numeric_keys = [
        "anchor_ssim_delta",
        "edge_iou_delta",
        "drift_px_delta",
        "flow_accel_over_speed_delta",
        "warp_error_delta",
        "motion_energy_delta",
        "runtime_ratio",
    ]
    aggregate: dict[str, Any] = {"num_cases": len(filtered)}
    for key in numeric_keys:
        values = [float(item[key]) for item in filtered if item.get(key) is not None]
        aggregate[f"{key}_mean"] = float(np.mean(values)) if values else None
    aggregate["spatial_anchor_ssim_wins"] = sum(1 for item in filtered if item["anchor_ssim_delta"] > 0.0)
    aggregate["spatial_edge_iou_wins"] = sum(1 for item in filtered if item["edge_iou_delta"] > 0.0)
    aggregate["spatial_drift_wins"] = sum(1 for item in filtered if item["drift_px_delta"] < 0.0)
    aggregate["smooth_flow_accel_wins"] = sum(
        1 for item in filtered if item["flow_accel_over_speed_delta"] < 0.0
    )
    aggregate["smooth_warp_error_wins"] = sum(1 for item in filtered if item["warp_error_delta"] < 0.0)
    return aggregate


def load_da_ablation(metrics_path: Path) -> dict[str, Any] | None:
    if not metrics_path.exists():
        return None

    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    records = payload.get("records", [])
    if not records:
        return None

    openloop_rmse = float(records[0]["openloop_rmse"])
    openloop_pcc = float(records[0]["openloop_pcc"])
    best_rmse = min(records, key=lambda item: item["da_rmse"])
    best_pcc = max(records, key=lambda item: item["da_pcc"])
    largest_size = max(records, key=lambda item: item["ensemble_size"])
    target_improvement = 0.90 * (openloop_rmse - float(best_rmse["da_rmse"]))
    elbow = next(
        (
            record
            for record in records
            if openloop_rmse - float(record["da_rmse"]) >= target_improvement
        ),
        best_rmse,
    )

    preferred_sizes = [8, 16, 32, 64, 96, 128, 160, 200, int(largest_size["ensemble_size"])]
    selected: list[dict[str, Any]] = []
    seen = set()
    for size in preferred_sizes:
        nearest = min(records, key=lambda item: abs(int(item["ensemble_size"]) - size))
        key = int(nearest["ensemble_size"])
        if key in seen:
            continue
        seen.add(key)
        selected.append(nearest)

    for record in selected:
        record["rmse_reduction_pct"] = 100.0 * (openloop_rmse - float(record["da_rmse"])) / max(openloop_rmse, 1e-8)
        record["pcc_gain"] = float(record["da_pcc"]) - openloop_pcc

    return {
        "path": str(metrics_path),
        "config": payload.get("config", {}),
        "openloop_rmse": openloop_rmse,
        "openloop_pcc": openloop_pcc,
        "selected_records": selected,
        "best_rmse_record": best_rmse,
        "best_pcc_record": best_pcc,
        "elbow_record": elbow,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_markdown_report(
    path: Path,
    video_metrics: list[dict[str, Any]],
    video_ablation: list[dict[str, Any]],
    video_ablation_aggregate: dict[str, Any] | None,
    qualitative_ablation_aggregate: dict[str, Any] | None,
    da_ablation: dict[str, Any] | None,
    skipped_video_specs: list[dict[str, str]] | None = None,
) -> None:
    lines = [
        "# Spatial Consistency and Physical Smoothness Benchmark",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Protocol",
        "",
        "- Spatial consistency is measured with anchor-frame SSIM, anchor edge IoU, and global phase-correlation drift.",
        "- Physical smoothness is measured with optical-flow acceleration, flow-normalized acceleration, warp error, and frame-delta acceleration.",
        "- Motion energy is reported as context because smooth but frozen clips can score well on smoothness.",
        "- Controlled DA ablation uses the saved Moving-MNIST latent-ETKF ensemble sweep, where RMSE/PCC measure target spatial fidelity.",
        "",
    ]
    if skipped_video_specs:
        lines.extend(
            [
                "## Skipped Inputs",
                "",
                "The following requested/default videos were unavailable in this environment and were skipped:",
                "",
            ]
        )
        for item in skipped_video_specs:
            lines.append(f"- `{item['case']}` / `{item['variant']}`: `{item['path']}`")
        lines.append("")
    lines.extend(
        [
            "## Video Retrieval Ablation",
            "",
            "| Case | Variant | Frames | Anchor SSIM ↑ | Edge IoU ↑ | Drift px ↓ | Flow Accel/Speed ↓ | Warp Err ↓ | Motion Energy | Runtime s |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for metric in video_metrics:
        lines.append(
            "| "
            + " | ".join(
                [
                    metric["case"],
                    metric["variant"],
                    fmt(metric["used_frames"], 0),
                    fmt(metric["anchor_ssim_mean"]),
                    fmt(metric["edge_iou_to_anchor_mean"]),
                    fmt(metric["global_drift_resized_px_mean"]),
                    fmt(metric["flow_acceleration_over_speed"]),
                    fmt(metric["warp_error_mean"]),
                    fmt(metric["motion_energy_mean_abs_frame_delta"]),
                    fmt(metric.get("runtime_seconds"), 1),
                ]
            )
            + " |"
        )

    if video_ablation:
        lines.extend(
            [
                "",
                "### Retrieved Observation Delta",
                "",
                "| Case | Anchor SSIM Δ ↑ | Edge IoU Δ ↑ | Drift Δ ↓ | Flow Accel/Speed Δ ↓ | Warp Err Δ ↓ | Motion Energy Δ | Runtime Ratio |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for item in video_ablation:
            lines.append(
                "| "
                + " | ".join(
                    [
                        item["case"],
                        fmt(item["anchor_ssim_delta"]),
                        fmt(item["edge_iou_delta"]),
                        fmt(item["drift_px_delta"]),
                        fmt(item["flow_accel_over_speed_delta"]),
                        fmt(item["warp_error_delta"]),
                        fmt(item["motion_energy_delta"]),
                        fmt(item["runtime_ratio"], 2),
                    ]
                )
                + " |"
            )
    def append_aggregate_section(title: str, aggregate: dict[str, Any]) -> None:
        total = int(aggregate["num_cases"])
        lines.extend(
            [
                "",
                f"### {title}",
                "",
                (
                    f"Across {total} paired cases, retrieved observation changes anchor SSIM by "
                    f"{fmt(aggregate['anchor_ssim_delta_mean'])} on average, edge IoU by "
                    f"{fmt(aggregate['edge_iou_delta_mean'])}, drift by "
                    f"{fmt(aggregate['drift_px_delta_mean'])} resized px, flow-normalized "
                    f"acceleration by {fmt(aggregate['flow_accel_over_speed_delta_mean'])}, "
                    f"warp error by {fmt(aggregate['warp_error_delta_mean'])}, and motion energy by "
                    f"{fmt(aggregate['motion_energy_delta_mean'])}."
                ),
                (
                    "Win counts for retrieved observation: "
                    f"anchor SSIM {aggregate['spatial_anchor_ssim_wins']}/{total}, "
                    f"edge IoU {aggregate['spatial_edge_iou_wins']}/{total}, "
                    f"drift {aggregate['spatial_drift_wins']}/{total}, "
                    f"flow acceleration {aggregate['smooth_flow_accel_wins']}/{total}, "
                    f"warp error {aggregate['smooth_warp_error_wins']}/{total}."
                ),
                (
                    f"Mean runtime ratio is {fmt(aggregate['runtime_ratio_mean'], 2)}x "
                    "where runtime metadata is available."
                ),
            ]
        )

    if video_ablation_aggregate:
        append_aggregate_section("Aggregate Video Result", video_ablation_aggregate)
    if qualitative_ablation_aggregate:
        append_aggregate_section("Aggregate Non-Smoke Qualitative Result", qualitative_ablation_aggregate)

    if da_ablation:
        lines.extend(
            [
                "",
                "## Controlled DA Ensemble Ablation",
                "",
                f"Source: `{da_ablation['path']}`",
                "",
                f"Open-loop reference: RMSE {da_ablation['openloop_rmse']:.4f}, PCC {da_ablation['openloop_pcc']:.4f}.",
                "",
                "| Ensemble | DA RMSE ↓ | RMSE Reduction % ↑ | DA PCC ↑ | PCC Gain ↑ | Rel. Entropy ↓ | Runtime x |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for record in da_ablation["selected_records"]:
            lines.append(
                "| "
                + " | ".join(
                    [
                        fmt(record["ensemble_size"], 0),
                        fmt(record["da_rmse"]),
                        fmt(record["rmse_reduction_pct"], 2),
                        fmt(record["da_pcc"]),
                        fmt(record["pcc_gain"]),
                        fmt(record["relative_entropy"], 2),
                        fmt(record["runtime_ratio"], 2),
                    ]
                )
                + " |"
            )

        best = da_ablation["best_rmse_record"]
        elbow = da_ablation["elbow_record"]
        lines.extend(
            [
                "",
                "### DA Takeaway",
                "",
                (
                    f"Best RMSE in the saved sweep is ensemble {int(best['ensemble_size'])} "
                    f"with RMSE {best['da_rmse']:.4f} and PCC {best['da_pcc']:.4f}. "
                    f"The 90%-of-best improvement elbow occurs at ensemble {int(elbow['ensemble_size'])}, "
                    f"where runtime is {elbow['runtime_ratio']:.2f}x open-loop."
                ),
            ]
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.video:
        video_specs = [parse_video_spec(item) for item in args.video]
    else:
        video_specs = [parse_video_spec(item) for item in DEFAULT_VIDEO_SPECS]
        if not args.no_discover_qualitative:
            video_specs.extend(discover_qualitative_specs(args.qualitative_root))
            video_specs.extend(discover_rgda_openvid_specs(args.rgda_openvid_root))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    skipped_video_specs = [
        {"case": spec.case, "variant": spec.variant, "path": str(spec.path)}
        for spec in video_specs
        if not spec.path.exists()
    ]
    video_specs = [spec for spec in video_specs if spec.path.exists()]
    if not video_specs:
        raise FileNotFoundError("No benchmark video inputs were found.")

    video_metrics = [
        benchmark_video(
            spec,
            resize_width=args.resize_width,
            max_frames=args.max_frames,
            fallback_manifest=args.run_manifest,
        )
        for spec in video_specs
    ]
    video_ablation = summarize_video_ablation(video_metrics)
    video_ablation_aggregate = aggregate_video_ablation(video_ablation)
    qualitative_video_ablation = [item for item in video_ablation if not is_smoke_case(str(item["case"]))]
    qualitative_ablation_aggregate = aggregate_video_ablation(qualitative_video_ablation)
    da_ablation = load_da_ablation(args.da_ensemble_metrics)

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": {
            "resize_width": args.resize_width,
            "max_frames": args.max_frames,
            "higher_is_better": ["anchor_ssim_mean", "edge_iou_to_anchor_mean", "laplacian_sharpness_mean"],
            "lower_is_better": [
                "anchor_mse_mean",
                "global_drift_resized_px_mean",
                "flow_acceleration_over_speed",
                "warp_error_mean",
                "temporal_accel_mean_abs_delta",
            ],
        },
        "skipped_video_specs": skipped_video_specs,
        "video_metrics": video_metrics,
        "video_ablation": video_ablation,
        "video_ablation_aggregate": video_ablation_aggregate,
        "qualitative_ablation_aggregate": qualitative_ablation_aggregate,
        "da_ablation": da_ablation,
    }

    metrics_path = args.output_dir / "spatial_smoothness_metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_csv(args.output_dir / "video_metrics.csv", video_metrics)
    write_markdown_report(
        args.output_dir / "benchmark_report.md",
        video_metrics,
        video_ablation,
        video_ablation_aggregate,
        qualitative_ablation_aggregate,
        da_ablation,
        skipped_video_specs,
    )

    print(f"Saved metrics to {metrics_path}")
    print(f"Saved report to {args.output_dir / 'benchmark_report.md'}")


if __name__ == "__main__":
    main()
