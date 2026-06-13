#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a LanguageBind video index over extracted OpenVid clips.")
    parser.add_argument("--openvid-root", required=True, type=Path, help="Directory containing extracted OpenVid videos")
    parser.add_argument("--index-dir", required=True, type=Path, help="Output index directory")
    parser.add_argument("--manifest", type=Path, help="Optional OpenVid metadata file: json/jsonl/csv/tsv")
    parser.add_argument("--max-videos", type=int, help="Optional cap for smoke tests")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--skip-errors", action="store_true", help="Skip unreadable videos instead of failing the job")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--languagebind-cache-dir", type=Path)
    parser.add_argument("--languagebind-video-type", default="LanguageBind_Video_FT")
    parser.add_argument("--languagebind-tokenizer", default="lb203/LanguageBind_Image")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from rgda_pipeline.languagebind_embedder import LanguageBindTextVideoEmbedder
    from rgda_pipeline.openvid import discover_openvid_entries
    from rgda_pipeline.retrieval import build_openvid_index

    entries = discover_openvid_entries(
        root=args.openvid_root,
        metadata_path=args.manifest,
        max_videos=args.max_videos,
    )
    embedder = LanguageBindTextVideoEmbedder(
        video_clip_type=args.languagebind_video_type,
        tokenizer_name=args.languagebind_tokenizer,
        cache_dir=args.languagebind_cache_dir,
        device=args.device,
    )
    build_openvid_index(
        entries=entries,
        index_dir=args.index_dir.expanduser().resolve(),
        embedder=embedder,
        batch_size=args.batch_size,
        skip_errors=args.skip_errors,
    )
    print(f"Indexed {len(entries)} videos into {args.index_dir}")


if __name__ == "__main__":
    main()
