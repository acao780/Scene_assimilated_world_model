#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path

# Xet transport has been unstable on this workstation for large model downloads.
# Force the classic hub download path so resume/retry uses plain HTTP transfers.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

from huggingface_hub import snapshot_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download the Video-As-Prompt Wan2.1 model locally.")
    parser.add_argument(
        "--repo-id",
        default="ByteDance/Video-As-Prompt-Wan2.1-14B",
        help="Hugging Face repo id to download.",
    )
    parser.add_argument("--local-dir", required=True, help="Target local directory.")
    parser.add_argument("--max-workers", type=int, default=8, help="Parallel download workers.")
    return parser.parse_args()


def clear_stale_locks(local_dir: Path) -> None:
    download_cache = local_dir / ".cache" / "huggingface" / "download"
    if not download_cache.exists():
        return
    for lock_file in download_cache.rglob("*.lock"):
        lock_file.unlink(missing_ok=True)


def main() -> None:
    args = parse_args()
    local_dir = Path(args.local_dir).expanduser().resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    clear_stale_locks(local_dir)

    snapshot_download(
        repo_id=args.repo_id,
        local_dir=str(local_dir),
        max_workers=args.max_workers,
        resume_download=True,
    )

    (local_dir / ".download_complete").write_text("ok\n")
    print(f"download_complete {local_dir}")


if __name__ == "__main__":
    main()
