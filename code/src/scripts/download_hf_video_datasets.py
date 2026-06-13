#!/usr/bin/env python3
"""Download selected Hugging Face video datasets for the TI2V DA project.

This script is intended to run on the remote L40 server. Downloads are
resumable through `snapshot_download`.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import snapshot_download


DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/home/yudanni/ssd/datasets"))
MSRVTT_REPO = os.environ.get("MSRVTT_REPO", "VLM2Vec/MSR-VTT")
VATEX_REPO = os.environ.get("VATEX_REPO", "VLM2Vec/VATEX")
OPENVID_REPO = os.environ.get("OPENVID_REPO", "lodestones/OpenVid-1M")
DEFAULT_DATASETS = os.environ.get("HF_VIDEO_DATASETS", "msrvtt,openvid")
OPENVID_MODE = os.environ.get("OPENVID_MODE", "subset").strip().lower()
OPENVID_PART_COUNT = int(os.environ.get("OPENVID_PART_COUNT", "24"))
MAX_WORKERS = int(os.environ.get("HF_MAX_WORKERS", "4"))


def log(msg: str) -> None:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{now}] {msg}", flush=True)


def write_manifest(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def snapshot_dataset(
    *,
    repo_id: str,
    target: Path,
    mode: str,
    allow_patterns: list[str] | None = None,
    extra_manifest: dict | None = None,
) -> None:
    log(f"Starting {repo_id} download into {target} (mode={mode})")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(target),
        allow_patterns=allow_patterns,
        max_workers=MAX_WORKERS,
    )
    manifest = {
        "repo_id": repo_id,
        "repo_type": "dataset",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
    }
    if allow_patterns is not None:
        manifest["allow_patterns"] = allow_patterns
    if extra_manifest:
        manifest.update(extra_manifest)
    write_manifest(target / "_download_manifest.json", manifest)
    log(f"Finished {repo_id} download")


def download_msrvtt() -> None:
    snapshot_dataset(
        repo_id=MSRVTT_REPO,
        target=DATA_ROOT / "MSR-VTT_hf",
        mode="full_snapshot",
    )


def download_vatex() -> None:
    snapshot_dataset(
        repo_id=VATEX_REPO,
        target=DATA_ROOT / "VATEX_hf",
        mode="full_snapshot",
    )


def build_openvid_patterns(part_count: int) -> list[str]:
    patterns = [".gitattributes", "OpenVid-1M.png"]
    patterns.extend([f"OpenVid_part{i}.zip" for i in range(part_count)])
    return patterns


def download_openvid_subset() -> None:
    allow_patterns = build_openvid_patterns(OPENVID_PART_COUNT)
    snapshot_dataset(
        repo_id=OPENVID_REPO,
        target=DATA_ROOT / "OpenVid-1M_subset_hf",
        mode="subset_snapshot",
        allow_patterns=allow_patterns,
        extra_manifest={"openvid_part_count": OPENVID_PART_COUNT},
    )


def download_openvid_full() -> None:
    snapshot_dataset(
        repo_id=OPENVID_REPO,
        target=DATA_ROOT / "OpenVid-1M_hf",
        mode="full_snapshot",
    )


def parse_requested_datasets(raw_value: str) -> list[str]:
    requested = []
    for item in raw_value.split(","):
        name = item.strip().lower()
        if not name:
            continue
        requested.append(name)
    return requested


def validate_requested_datasets(requested: list[str]) -> None:
    supported = {"msrvtt", "vatex", "openvid", "openvid_subset", "openvid_full"}
    unknown = sorted(set(requested) - supported)
    if unknown:
        raise ValueError(
            "Unsupported dataset(s): "
            + ", ".join(unknown)
            + ". Supported values: "
            + ", ".join(sorted(supported))
        )
    if "openvid" in requested and OPENVID_MODE not in {"subset", "full"}:
        raise ValueError(
            f"Unsupported OPENVID_MODE={OPENVID_MODE!r}. Use 'subset' or 'full'."
        )


def run_requested_downloads(requested: list[str]) -> None:
    for name in requested:
        if name == "msrvtt":
            download_msrvtt()
        elif name == "vatex":
            download_vatex()
        elif name == "openvid_subset":
            download_openvid_subset()
        elif name == "openvid_full":
            download_openvid_full()
        elif name == "openvid":
            if OPENVID_MODE == "full":
                download_openvid_full()
            else:
                download_openvid_subset()
        else:
            raise AssertionError(f"Unhandled dataset selector: {name}")


def main() -> None:
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    requested = parse_requested_datasets(DEFAULT_DATASETS)
    validate_requested_datasets(requested)
    log(f"Dataset root: {DATA_ROOT}")
    log(f"Requested datasets: {requested}")
    log(f"Max workers: {MAX_WORKERS}")
    if "openvid" in requested:
        log(f"OpenVid mode: {OPENVID_MODE}")
    run_requested_downloads(requested)
    log("All requested dataset downloads completed")


if __name__ == "__main__":
    main()
