#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from rgda_pipeline.openvid import OpenVidEntry, save_entries_jsonl


HUMAN_WORDS = {
    "man",
    "woman",
    "person",
    "people",
    "boy",
    "girl",
    "guy",
    "lady",
    "child",
    "children",
    "adult",
    "human",
    "he",
    "she",
    "they",
    "someone",
    "somebody",
}

MOTION_WORDS = {
    "walk",
    "walking",
    "run",
    "running",
    "jog",
    "jogging",
    "jump",
    "jumping",
    "dance",
    "dancing",
    "swim",
    "swimming",
    "ride",
    "riding",
    "climb",
    "climbing",
    "turn",
    "turning",
    "spin",
    "spinning",
    "play",
    "playing",
    "crawl",
    "crawling",
    "kick",
    "kicking",
    "throw",
    "throwing",
    "catch",
    "catching",
    "exercise",
    "exercising",
    "workout",
    "stretch",
    "stretching",
    "box",
    "boxing",
    "fight",
    "fighting",
    "lift",
    "lifting",
    "push",
    "pull",
    "skate",
    "skating",
    "ski",
    "skiing",
    "surf",
    "surfing",
    "dribble",
    "dribbling",
    "hit",
    "hitting",
    "batting",
    "swing",
    "swinging",
    "drive",
    "driving",
    "bike",
    "biking",
    "cycle",
    "cycling",
    "march",
    "marching",
    "flip",
    "flipping",
    "cartwheel",
    "cartwheeling",
}

MOTION_PATTERNS = (
    re.compile(r"\b(is|are|was|were)\s+\w+ing\b"),
    re.compile(r"\bto\s+\w+\b"),
)


@dataclass
class Candidate:
    video_id: str
    video_file: str
    caption: str
    score: int
    payload: dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a small human-motion retrieval manifest from a captioned video dataset."
    )
    parser.add_argument("--dataset-root", required=True, type=Path, help="Dataset root containing raw_videos/")
    parser.add_argument("--input-json", required=True, type=Path, help="Caption json file, e.g. msrvtt_train_9k.json")
    parser.add_argument("--output", required=True, type=Path, help="Output jsonl manifest in OpenVidEntry format")
    parser.add_argument("--max-videos", type=int, default=200, help="Maximum number of videos to keep")
    parser.add_argument("--min-score", type=int, default=2, help="Minimum motion score for inclusion")
    parser.add_argument(
        "--dedupe-video-id",
        action="store_true",
        help="Keep only the best caption per video_id",
    )
    return parser.parse_args()


def normalize_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def score_caption(text: str) -> int:
    tokens = normalize_tokens(text)
    token_set = set(tokens)
    score = 0
    if token_set & HUMAN_WORDS:
        score += 2
    if token_set & MOTION_WORDS:
        score += 2
    if any(p.search(text.lower()) for p in MOTION_PATTERNS):
        score += 1
    return score


def iter_caption_rows(path: Path) -> Iterable[dict]:
    payload = json.loads(path.read_text())
    if isinstance(payload, list):
        yield from payload
        return
    if isinstance(payload, dict):
        rows = payload.get("data") or payload.get("rows") or payload.get("items")
        if isinstance(rows, list):
            yield from rows
            return
    raise ValueError(f"Unsupported json structure in {path}")


def iter_candidates(rows: Iterable[dict], dataset_root: Path) -> Iterable[Candidate]:
    raw_videos = dataset_root / "raw_videos"
    for row in rows:
        if not isinstance(row, dict):
            continue
        captions = row.get("caption")
        if isinstance(captions, str):
            captions = [captions]
        if not isinstance(captions, list):
            continue
        video_id = str(row.get("video_id") or row.get("id") or "").strip()
        video_file = str(row.get("video") or f"{video_id}.mp4").strip()
        if not video_id or not video_file:
            continue
        video_path = raw_videos / video_file
        if not video_path.exists():
            continue
        for caption in captions:
            if not isinstance(caption, str):
                continue
            clean = caption.strip()
            if not clean:
                continue
            score = score_caption(clean)
            yield Candidate(
                video_id=video_id,
                video_file=video_file,
                caption=clean,
                score=score,
                payload=row,
            )


def choose_best(candidates: Iterable[Candidate], dedupe_video_id: bool) -> list[Candidate]:
    accepted = [c for c in candidates]
    accepted.sort(key=lambda c: (-c.score, c.video_id, c.caption))
    if not dedupe_video_id:
        return accepted
    best_by_video: dict[str, Candidate] = {}
    for candidate in accepted:
        best_by_video.setdefault(candidate.video_id, candidate)
    return list(best_by_video.values())


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.expanduser().resolve()
    input_json = args.input_json.expanduser().resolve()
    output = args.output.expanduser().resolve()

    candidates = [
        c for c in choose_best(iter_candidates(iter_caption_rows(input_json), dataset_root), args.dedupe_video_id)
        if c.score >= args.min_score
    ]
    selected = candidates[: args.max_videos]

    entries = [
        OpenVidEntry(
            video_path=str((dataset_root / "raw_videos" / c.video_file).resolve()),
            caption=c.caption,
            source_id=c.video_id,
            metadata={
                "dataset": "MSR-VTT",
                "score": c.score,
                "video": c.video_file,
                "category": c.payload.get("category"),
                "url": c.payload.get("url"),
                "start_time": c.payload.get("start time"),
                "end_time": c.payload.get("end time"),
            },
        )
        for c in selected
    ]
    save_entries_jsonl(entries, output)
    stats = {
        "dataset_root": str(dataset_root),
        "input_json": str(input_json),
        "output": str(output),
        "selected_videos": len(entries),
        "max_videos": args.max_videos,
        "min_score": args.min_score,
        "dedupe_video_id": args.dedupe_video_id,
        "sample_captions": [entry.caption for entry in entries[:10]],
    }
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
