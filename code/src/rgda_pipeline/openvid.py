from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


VIDEO_SUFFIXES = {".mp4", ".webm", ".mkv", ".mov", ".avi"}
PATH_KEYS = ("video_path", "path", "video", "file", "filename", "filepath")
CAPTION_KEYS = ("caption", "text", "prompt", "description", "label")


@dataclass
class OpenVidEntry:
    video_path: str
    caption: str = ""
    source_id: str = ""
    metadata: dict | None = None

    def to_jsonable(self) -> dict:
        return asdict(self)


def save_entries_jsonl(entries: Iterable[OpenVidEntry], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for entry in entries:
            handle.write(json.dumps(entry.to_jsonable(), ensure_ascii=False) + "\n")


def load_entries_jsonl(path: Path) -> list[OpenVidEntry]:
    entries: list[OpenVidEntry] = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            entries.append(OpenVidEntry(**payload))
    return entries


def _first_present(row: dict, keys: tuple[str, ...]) -> str:
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _iter_metadata_rows(path: Path) -> Iterable[dict]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open() as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield json.loads(line)
        return

    if suffix == ".json":
        payload = json.loads(path.read_text())
        if isinstance(payload, list):
            for row in payload:
                if isinstance(row, dict):
                    yield row
        elif isinstance(payload, dict):
            rows = payload.get("data") or payload.get("rows") or payload.get("items")
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict):
                        yield row
        return

    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open(newline="") as handle:
            yield from csv.DictReader(handle, delimiter=delimiter)
        return

    raise ValueError(f"Unsupported metadata format: {path}")


def _resolve_video_path(raw_path: str, root: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    candidate = root / path
    if candidate.exists():
        return candidate
    basename_matches = list(root.rglob(path.name))
    if basename_matches:
        return basename_matches[0]
    return candidate


def entries_from_metadata(root: Path, metadata_path: Path, max_videos: int | None = None) -> list[OpenVidEntry]:
    entries: list[OpenVidEntry] = []
    for row in _iter_metadata_rows(metadata_path):
        raw_path = _first_present(row, PATH_KEYS)
        if not raw_path:
            continue
        video_path = _resolve_video_path(raw_path, root)
        if video_path.suffix.lower() not in VIDEO_SUFFIXES:
            continue
        caption = _first_present(row, CAPTION_KEYS)
        source_id = str(row.get("id") or row.get("video_id") or video_path.stem)
        entries.append(
            OpenVidEntry(
                video_path=str(video_path),
                caption=caption,
                source_id=source_id,
                metadata={k: v for k, v in row.items() if k not in set(PATH_KEYS + CAPTION_KEYS)},
            )
        )
        if max_videos is not None and len(entries) >= max_videos:
            break
    return entries


def discover_video_entries(root: Path, max_videos: int | None = None) -> list[OpenVidEntry]:
    entries: list[OpenVidEntry] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_SUFFIXES:
            continue
        entries.append(OpenVidEntry(video_path=str(path), caption=path.stem.replace("_", " "), source_id=path.stem))
        if max_videos is not None and len(entries) >= max_videos:
            break
    return entries


def discover_openvid_entries(
    root: Path,
    metadata_path: Path | None = None,
    max_videos: int | None = None,
) -> list[OpenVidEntry]:
    root = root.expanduser().resolve()
    if metadata_path is not None:
        entries = entries_from_metadata(root, metadata_path.expanduser().resolve(), max_videos=max_videos)
    else:
        entries = discover_video_entries(root, max_videos=max_videos)
    if not entries:
        raise FileNotFoundError(
            f"No extracted video files found under {root}. If your OpenVid shards are still zip files, "
            "extract the selected shard(s) first or pass a manifest that points at real video files."
        )
    return entries
