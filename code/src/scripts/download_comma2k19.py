#!/usr/bin/env python3
"""Download selected official comma2k19 chunks via Academic Torrents."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

try:
    import libtorrent as lt
except ImportError as exc:  # pragma: no cover - import-time guard
    raise SystemExit(
        "libtorrent is required. Install it with `python -m pip install --user libtorrent`."
    ) from exc


TORRENT_URL = "https://academictorrents.com/download/65a2fbc964078aff62076ff4e103f18b951c5ddb.torrent"
TORRENT_NAME = "comma2k19.torrent"
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/raw/comma2k19"),
        help="Directory where the selected chunk archives will be saved.",
    )
    parser.add_argument(
        "--chunk",
        action="append",
        default=[],
        help="Chunk archive to download, e.g. Chunk_1.zip. Repeatable.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download all comma2k19 chunks instead of a selected subset.",
    )
    parser.add_argument(
        "--poll-seconds",
        type=float,
        default=5.0,
        help="Progress refresh interval.",
    )
    return parser.parse_args()


def ensure_torrent(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    torrent_path = out_dir / TORRENT_NAME
    if torrent_path.exists():
        return torrent_path
    print(f"Downloading torrent metadata to {torrent_path} ...", flush=True)
    import requests

    response = requests.get(TORRENT_URL, headers={"User-Agent": USER_AGENT}, timeout=60)
    response.raise_for_status()
    torrent_path.write_bytes(response.content)
    return torrent_path


def human_size(num_bytes: float) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(num_bytes)
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def list_files(info: lt.torrent_info) -> list[str]:
    return [info.files().file_path(i) for i in range(info.num_files())]


def main() -> int:
    args = parse_args()
    torrent_path = ensure_torrent(args.out_dir)
    info = lt.torrent_info(str(torrent_path))
    available = list_files(info)

    basename_to_full = {Path(name).name: name for name in available}

    if args.all:
        selected = set(available)
    else:
        requested = args.chunk or ["Chunk_1.zip"]
        selected = set()
        missing = []
        for item in requested:
            if item in available:
                selected.add(item)
            elif item in basename_to_full:
                selected.add(basename_to_full[item])
            else:
                missing.append(item)
        if missing:
            print("Unknown chunk(s):", ", ".join(missing), file=sys.stderr)
            print("Available files:", file=sys.stderr)
            for name in available:
                print(f"  - {name}", file=sys.stderr)
            return 2

    print("Selected chunk(s):")
    for name in sorted(selected):
        print(f"  - {name}")

    session = lt.session({"listen_interfaces": "0.0.0.0:6881"})
    handle = session.add_torrent({"ti": info, "save_path": str(args.out_dir)})

    priorities = []
    wanted_indices = []
    for index, name in enumerate(available):
        if name in selected:
            priorities.append(4)
            wanted_indices.append(index)
        else:
            priorities.append(0)
    handle.prioritize_files(priorities)
    handle.set_sequential_download(True)

    print("Starting torrent session ...", flush=True)
    started = time.time()

    while True:
        status = handle.status()
        file_progress = handle.file_progress()
        downloaded = sum(file_progress[index] for index in wanted_indices)
        total = sum(info.files().file_size(index) for index in wanted_indices)
        done = all(file_progress[index] >= info.files().file_size(index) for index in wanted_indices)

        line = (
            f"[{time.strftime('%H:%M:%S')}] "
            f"state={status.state} progress={100.0 * downloaded / max(total, 1):5.1f}% "
            f"down={human_size(status.download_rate)}/s "
            f"up={human_size(status.upload_rate)}/s "
            f"peers={status.num_peers} "
            f"elapsed={int(time.time() - started)}s"
        )
        print(line, flush=True)

        for index in wanted_indices:
            name = available[index]
            current = file_progress[index]
            size = info.files().file_size(index)
            print(f"    {name}: {human_size(current)} / {human_size(size)}", flush=True)

        if done:
            print("Selected chunk downloads complete.", flush=True)
            break

        time.sleep(args.poll_seconds)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
