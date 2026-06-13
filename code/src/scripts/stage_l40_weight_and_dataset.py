#!/usr/bin/env python3
"""Stage requested model weights/datasets locally, zip them, and ship to L40."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STAGING_ROOT = PROJECT_ROOT / "weight_and_dataset"
DOWNLOAD_ROOT = STAGING_ROOT / "downloads"
ARCHIVE_ROOT = STAGING_ROOT / "archives"
LOG_ROOT = STAGING_ROOT / "logs"
STATE_ROOT = STAGING_ROOT / "state"
MANIFEST_PATH = STAGING_ROOT / "destination_paths.json"
STATE_PATH = STATE_ROOT / "transfer_state.json"

REMOTE_USER = "yudanni"
REMOTE_HOST = "172.16.43.21"
REMOTE_PORT = "2222"
SSH_KEY = Path("/Users/danielyu/.ssh/id_ed25519_l40")

REMOTE_MODEL_ROOT = "/home/yudanni/hdd/models"
REMOTE_DATASET_ROOT = "/home/yudanni/hdd/datasets"
REMOTE_TORCH_CHECKPOINT_ROOT = "/home/yudanni/hdd/.cache/torch/hub/checkpoints"

RAFT_URL = "https://download.pytorch.org/models/raft_large_C_T_SKHT_V2-ff5fadd5.pth"
RAFT_FILENAME = "raft_large_C_T_SKHT_V2-ff5fadd5.pth"


@dataclass(frozen=True)
class Asset:
    asset_id: str
    label: str
    kind: str
    source_type: str
    source: str
    repo_type: str | None
    local_subdir: str
    remote_extract_dir: str
    allow_patterns: list[str] | None = None
    selected_bytes: int | None = None

    @property
    def local_path(self) -> Path:
        return DOWNLOAD_ROOT / self.local_subdir

    @property
    def archive_path(self) -> Path:
        return ARCHIVE_ROOT / f"{self.local_subdir}.zip"

    @property
    def remote_archive_path(self) -> str:
        return f"{self.remote_extract_dir.rstrip('/')}.zip"


OPENVID_PATTERNS = [".gitattributes", "OpenVid-1M.png"] + [
    f"OpenVid_part{i}.zip" for i in range(24)
]

ASSETS: list[Asset] = [
    Asset(
        "languagebind_video_ft",
        "LanguageBind/LanguageBind_Video_FT",
        "model",
        "huggingface",
        "LanguageBind/LanguageBind_Video_FT",
        "model",
        "LanguageBind_Video_FT",
        f"{REMOTE_MODEL_ROOT}/LanguageBind_Video_FT",
    ),
    Asset(
        "languagebind_image",
        "LanguageBind/LanguageBind_Image",
        "model",
        "huggingface",
        "LanguageBind/LanguageBind_Image",
        "model",
        "LanguageBind_Image",
        f"{REMOTE_MODEL_ROOT}/LanguageBind_Image",
    ),
    Asset(
        "languagebind_depth",
        "LanguageBind/LanguageBind_Depth",
        "model",
        "huggingface",
        "LanguageBind/LanguageBind_Depth",
        "model",
        "LanguageBind_Depth",
        f"{REMOTE_MODEL_ROOT}/LanguageBind_Depth",
    ),
    Asset(
        "depth_anything_v2_large",
        "depth-anything/Depth-Anything-V2-Large-hf",
        "model",
        "huggingface",
        "depth-anything/Depth-Anything-V2-Large-hf",
        "model",
        "Depth-Anything-V2-Large-hf",
        f"{REMOTE_MODEL_ROOT}/Depth-Anything-V2-Large-hf",
    ),
    Asset(
        "raft_large",
        "torchvision RAFT Large weights",
        "model",
        "url",
        RAFT_URL,
        None,
        "torchvision_RAFT_Large",
        f"{REMOTE_TORCH_CHECKPOINT_ROOT}/{RAFT_FILENAME}",
    ),
    Asset(
        "msr_vtt",
        "VLM2Vec/MSR-VTT",
        "dataset",
        "huggingface",
        "VLM2Vec/MSR-VTT",
        "dataset",
        "MSR-VTT",
        f"{REMOTE_DATASET_ROOT}/MSR-VTT",
    ),
    Asset(
        "openvid_subset",
        "lodestones/OpenVid-1M subset OpenVid_part0.zip to OpenVid_part23.zip",
        "dataset",
        "huggingface",
        "lodestones/OpenVid-1M",
        "dataset",
        "OpenVid-1M-subset",
        f"{REMOTE_DATASET_ROOT}/OpenVid-1M-subset",
        allow_patterns=OPENVID_PATTERNS,
        selected_bytes=960_711_404_315,
    ),
]


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def ensure_layout() -> None:
    for path in (DOWNLOAD_ROOT, ARCHIVE_ROOT, LOG_ROOT, STATE_ROOT):
        path.mkdir(parents=True, exist_ok=True)


def load_state() -> dict[str, Any]:
    if not STATE_PATH.exists():
        return {"updated_at": now(), "assets": {}}
    return json.loads(STATE_PATH.read_text())


def save_state(state: dict[str, Any]) -> None:
    state["updated_at"] = now()
    STATE_PATH.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")


def mark(asset: Asset, key: str, value: Any) -> None:
    state = load_state()
    asset_state = state.setdefault("assets", {}).setdefault(asset.asset_id, {})
    asset_state[key] = value
    asset_state["updated_at"] = now()
    save_state(state)


def manifest_dict() -> dict[str, Any]:
    return {
        "created_at": now(),
        "local_staging_root": str(STAGING_ROOT),
        "ssh": {
            "user": REMOTE_USER,
            "host": REMOTE_HOST,
            "port": REMOTE_PORT,
            "identity_file": str(SSH_KEY),
        },
        "remote_roots": {
            "models": REMOTE_MODEL_ROOT,
            "datasets": REMOTE_DATASET_ROOT,
            "torch_checkpoints": REMOTE_TORCH_CHECKPOINT_ROOT,
        },
        "assets": [
            {
                "asset_id": asset.asset_id,
                "label": asset.label,
                "kind": asset.kind,
                "source_type": asset.source_type,
                "source": asset.source,
                "repo_type": asset.repo_type,
                "allow_patterns": asset.allow_patterns,
                "selected_bytes": asset.selected_bytes,
                "local_path": str(asset.local_path),
                "local_archive_path": str(asset.archive_path),
                "remote_extract_path": asset.remote_extract_dir,
                "remote_archive_path": asset.remote_archive_path,
            }
            for asset in ASSETS
        ],
    }


def write_manifest() -> None:
    ensure_layout()
    MANIFEST_PATH.write_text(json.dumps(manifest_dict(), indent=2) + "\n")
    print(MANIFEST_PATH)


def available_bytes(path: Path) -> int:
    usage = shutil.disk_usage(path)
    return usage.free


def require_space_for_openvid(asset: Asset, force: bool) -> bool:
    if asset.asset_id != "openvid_subset" or force:
        return True
    needed = asset.selected_bytes or 0
    free = available_bytes(STAGING_ROOT)
    if needed > free:
        mark(
            asset,
            "blocked",
            {
                "reason": "insufficient_local_space",
                "needed_bytes": needed,
                "free_bytes": free,
                "note": "OpenVid selected files are already zip archives and exceed local free space.",
            },
        )
        print(
            f"BLOCKED {asset.asset_id}: needs {needed / 1e9:.1f} GB, "
            f"local free is {free / 1e9:.1f} GB",
            file=sys.stderr,
        )
        return False
    return True


def download_huggingface(asset: Asset, max_workers: int, endpoint: str | None) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("huggingface_hub is required for Hugging Face downloads") from exc

    kwargs: dict[str, Any] = {
        "repo_id": asset.source,
        "repo_type": asset.repo_type,
        "local_dir": str(asset.local_path),
        "max_workers": max_workers,
    }
    if asset.allow_patterns:
        kwargs["allow_patterns"] = asset.allow_patterns
    if endpoint:
        kwargs["endpoint"] = endpoint

    snapshot_download(**kwargs)


def download_url(asset: Asset) -> None:
    asset.local_path.mkdir(parents=True, exist_ok=True)
    target = asset.local_path / RAFT_FILENAME
    tmp = target.with_suffix(target.suffix + ".part")

    if target.exists() and target.stat().st_size > 0:
        return

    req = urllib.request.Request(asset.source, headers={"User-Agent": "codex-l40-asset-stager"})
    with urllib.request.urlopen(req, timeout=60) as response, tmp.open("wb") as out:
        shutil.copyfileobj(response, out, length=1024 * 1024)
    tmp.replace(target)


def download_asset(asset: Asset, max_workers: int, endpoint: str | None, force_openvid: bool) -> None:
    if not require_space_for_openvid(asset, force_openvid):
        return

    mark(asset, "download", {"status": "running", "started_at": now()})
    try:
        if asset.source_type == "huggingface":
            download_huggingface(asset, max_workers=max_workers, endpoint=endpoint)
        elif asset.source_type == "url":
            download_url(asset)
        else:
            raise ValueError(f"unknown source_type {asset.source_type}")
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        mark(asset, "download", {"status": status, "error": repr(exc), "finished_at": now()})
        raise
    mark(asset, "download", {"status": "done", "finished_at": now()})


def iter_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.is_file())


def zip_asset(asset: Asset) -> None:
    if not asset.local_path.exists():
        mark(asset, "zip", {"status": "skipped", "reason": "local_path_missing"})
        return

    mark(asset, "zip", {"status": "running", "started_at": now()})
    asset.archive_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = asset.archive_path.with_suffix(asset.archive_path.suffix + ".part")
    if tmp.exists():
        tmp.unlink()

    compression = zipfile.ZIP_STORED if asset.asset_id == "openvid_subset" else zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(tmp, "w", compression=compression, allowZip64=True) as zf:
        for file_path in iter_files(asset.local_path):
            arcname = Path(asset.local_subdir) / file_path.relative_to(asset.local_path)
            zf.write(file_path, arcname.as_posix())

    tmp.replace(asset.archive_path)
    mark(
        asset,
        "zip",
        {
            "status": "done",
            "finished_at": now(),
            "archive_bytes": asset.archive_path.stat().st_size,
        },
    )


def ssh_base() -> list[str]:
    return [
        "ssh",
        "-i",
        str(SSH_KEY),
        "-p",
        REMOTE_PORT,
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=20",
        "-o",
        "ServerAliveInterval=10",
        "-o",
        "ServerAliveCountMax=2",
    ]


def run_remote(command: str) -> None:
    subprocess.run(
        [*ssh_base(), f"{REMOTE_USER}@{REMOTE_HOST}", command],
        check=True,
    )


def remote_output(command: str) -> str:
    result = subprocess.run(
        [*ssh_base(), f"{REMOTE_USER}@{REMOTE_HOST}", command],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    return result.stdout.strip()


def local_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remote_sha256(path: str) -> str:
    output = remote_output(f"sha256sum {sh_quote(path)}")
    return output.split()[0]


def scp_asset(asset: Asset) -> None:
    if not asset.archive_path.exists():
        mark(asset, "scp", {"status": "skipped", "reason": "archive_missing"})
        return

    local_hash = local_sha256(asset.archive_path)
    archive_bytes = asset.archive_path.stat().st_size
    mark(
        asset,
        "scp",
        {
            "status": "running",
            "started_at": now(),
            "local_sha256": local_hash,
            "archive_bytes": archive_bytes,
            "remote_path": asset.remote_archive_path,
        },
    )
    remote_dir = str(Path(asset.remote_archive_path).parent)
    try:
        run_remote(f"mkdir -p {sh_quote(remote_dir)}")
        subprocess.run(
            [
                "scp",
                "-i",
                str(SSH_KEY),
                "-P",
                REMOTE_PORT,
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=20",
                str(asset.archive_path),
                f"{REMOTE_USER}@{REMOTE_HOST}:{asset.remote_archive_path}",
            ],
            check=True,
        )
        remote_hash = remote_sha256(asset.remote_archive_path)
    except Exception as exc:
        mark(asset, "scp", {"status": "failed", "error": repr(exc), "finished_at": now()})
        raise
    if remote_hash != local_hash:
        mark(
            asset,
            "scp",
            {
                "status": "checksum_mismatch",
                "finished_at": now(),
                "local_sha256": local_hash,
                "remote_sha256": remote_hash,
                "remote_path": asset.remote_archive_path,
            },
        )
        raise RuntimeError(f"Checksum mismatch for {asset.asset_id}")
    mark(
        asset,
        "scp",
        {
            "status": "verified",
            "finished_at": now(),
            "local_sha256": local_hash,
            "remote_sha256": remote_hash,
            "archive_bytes": archive_bytes,
            "remote_path": asset.remote_archive_path,
        },
    )


def asset_is_verified(asset: Asset) -> bool:
    state = load_state()
    asset_state = state.get("assets", {}).get(asset.asset_id, {})
    return asset_state.get("scp", {}).get("status") == "verified"


def cleanup_local_assets(assets: list[Asset]) -> None:
    unverified = [asset.asset_id for asset in assets if not asset_is_verified(asset)]
    if unverified:
        raise SystemExit(f"Refusing cleanup; unverified assets: {', '.join(unverified)}")

    for asset in assets:
        removed: list[str] = []
        if asset.archive_path.exists():
            asset.archive_path.unlink()
            removed.append(str(asset.archive_path))
        if asset.local_path.exists():
            if asset.local_path.is_dir():
                shutil.rmtree(asset.local_path)
            else:
                asset.local_path.unlink()
            removed.append(str(asset.local_path))
        mark(asset, "cleanup", {"status": "done", "finished_at": now(), "removed": removed})


def sh_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def selected_assets(names: list[str]) -> list[Asset]:
    if not names:
        return ASSETS
    by_id = {asset.asset_id: asset for asset in ASSETS}
    missing = [name for name in names if name not in by_id]
    if missing:
        raise SystemExit(f"Unknown asset id(s): {', '.join(missing)}")
    return [by_id[name] for name in names]


def status() -> None:
    state = load_state()
    print(json.dumps(state, indent=2, sort_keys=True))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step",
        choices=["manifest", "download", "zip", "scp", "cleanup-local", "transfer", "all", "status"],
        help="Pipeline step to run.",
    )
    parser.add_argument("--asset", action="append", default=[], help="Limit to one asset id; repeatable.")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--hf-endpoint", default=os.environ.get("HF_ENDPOINT"))
    parser.add_argument(
        "--force-openvid",
        action="store_true",
        help="Attempt OpenVid even if local free space is below the known selected size.",
    )
    args = parser.parse_args()

    ensure_layout()
    if args.step == "status":
        status()
        return 0

    write_manifest()
    assets = selected_assets(args.asset)

    if args.step in {"download", "all"}:
        for asset in assets:
            download_asset(asset, args.max_workers, args.hf_endpoint, args.force_openvid)

    if args.step in {"zip", "all"}:
        for asset in assets:
            zip_asset(asset)

    if args.step in {"scp", "all"}:
        for asset in assets:
            scp_asset(asset)

    if args.step == "transfer":
        for asset in assets:
            scp_asset(asset)
        cleanup_local_assets(assets)

    if args.step == "cleanup-local":
        cleanup_local_assets(assets)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
