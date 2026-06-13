#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def ffprobe_json(path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [
            "/opt/homebrew/bin/ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,nb_frames,r_frame_rate,avg_frame_rate,duration",
            "-show_entries",
            "format=duration,size",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)


def make_side_by_side(run_dir: Path, comparison_dir: Path) -> Path:
    baseline = run_dir / "wan22_baseline" / "wan22_baseline.mp4"
    ours = run_dir / "ours_vap" / "ours_vap.mp4"
    out = comparison_dir / "wan22_left_ours_right_side_by_side.mp4"
    filter_complex = (
        "[0:v]fps=16,setpts=N/(16*TB),scale=640:360:force_original_aspect_ratio=decrease,"
        "pad=640:360:(ow-iw)/2:(oh-ih)/2:color=white[a];"
        "[1:v]fps=16,setpts=N/(16*TB),scale=640:360:force_original_aspect_ratio=decrease,"
        "pad=640:360:(ow-iw)/2:(oh-ih)/2:color=white[b];"
        "[a][b]hstack=inputs=2,format=yuv420p[v]"
    )
    run(
        [
            "/opt/homebrew/bin/ffmpeg",
            "-y",
            "-i",
            str(baseline),
            "-i",
            str(ours),
            "-filter_complex",
            filter_complex,
            "-map",
            "[v]",
            "-r",
            "16",
            "-movflags",
            "+faststart",
            str(out),
        ]
    )
    return out


def extract_frames(run_dir: Path, frames_dir: Path) -> None:
    frames_dir.mkdir(parents=True, exist_ok=True)
    for prefix, video in [
        ("wan", run_dir / "wan22_baseline" / "wan22_baseline.mp4"),
        ("ours", run_dir / "ours_vap" / "ours_vap.mp4"),
    ]:
        run(
            [
                "/opt/homebrew/bin/ffmpeg",
                "-y",
                "-i",
                str(video),
                "-vf",
                "select='eq(n,0)+eq(n,8)+eq(n,16)',scale=480:270:force_original_aspect_ratio=decrease,"
                "pad=480:270:(ow-iw)/2:(oh-ih)/2:color=white",
                "-vsync",
                "0",
                str(frames_dir / f"{prefix}_%02d.png"),
            ]
        )


def make_frame_strip(run_dir: Path, comparison_dir: Path, prompt: str) -> Path:
    frames_dir = comparison_dir / "frames"
    extract_frames(run_dir, frames_dir)
    rows = [
        ("Wan2.2 baseline", [frames_dir / f"wan_{i:02d}.png" for i in range(1, 4)]),
        ("Ours + retrieved video", [frames_dir / f"ours_{i:02d}.png" for i in range(1, 4)]),
    ]
    cell_w, cell_h = 480, 270
    label_w = 270
    header_h = 80
    pad = 18
    out_w = label_w + cell_w * 3 + pad * 2
    out_h = header_h + cell_h * 2 + pad * 3
    canvas = Image.new("RGB", (out_w, out_h), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font_title = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 25)
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 21)
        small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 18)
    except OSError:
        font_title = font = small = ImageFont.load_default()
    draw.text((pad, 12), prompt, fill=(20, 20, 20), font=font_title)
    for j, text in enumerate(["early", "middle", "late"]):
        x = label_w + j * cell_w + pad
        draw.text((x + cell_w // 2 - 26, 50), text, fill=(70, 70, 70), font=small)
    for r, (label, paths) in enumerate(rows):
        y = header_h + pad + r * (cell_h + pad)
        color = (37, 79, 158) if r == 0 else (134, 70, 170)
        draw.rounded_rectangle((pad, y + 82, label_w - 12, y + 152), radius=8, fill=color)
        draw.multiline_text((pad + 18, y + 98), label, fill="white", font=font, spacing=4)
        for c, path in enumerate(paths):
            image = Image.open(path).convert("RGB")
            x = label_w + c * cell_w + pad
            canvas.paste(image, (x, y))
            draw.rectangle((x, y, x + cell_w - 1, y + cell_h - 1), outline=(210, 210, 210), width=1)
    out = comparison_dir / "wan22_vs_ours_frame_strip.png"
    canvas.save(out)
    return out


def summarize_run(run_dir: Path) -> dict[str, Any]:
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    comparison_dir = run_dir / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    side_by_side = make_side_by_side(run_dir, comparison_dir)
    strip = make_frame_strip(run_dir, comparison_dir, manifest["prompt"])
    baseline_video = run_dir / "wan22_baseline" / "wan22_baseline.mp4"
    ours_video = run_dir / "ours_vap" / "ours_vap.mp4"
    payload = {
        "run_dir": str(run_dir),
        "prompt": manifest["prompt"],
        "baseline_video": str(baseline_video),
        "ours_video": str(ours_video),
        "side_by_side": str(side_by_side),
        "frame_strip": str(strip),
        "baseline_elapsed_seconds": manifest["baseline_wan22"]["elapsed_seconds"],
        "ours_elapsed_seconds": manifest["ours_vap"]["elapsed_seconds"],
        "baseline_video_info": ffprobe_json(baseline_video),
        "ours_video_info": ffprobe_json(ours_video),
    }
    (comparison_dir / "summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="Directory containing qualitative run folders")
    parser.add_argument("--glob", default="rgda_qual6_20260502_v1_*")
    args = parser.parse_args()
    runs = sorted(path for path in args.root.glob(args.glob) if (path / "run_manifest.json").exists())
    summaries = [summarize_run(run_dir) for run_dir in runs]
    summary_dir = args.root / "rgda_qual6_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    (summary_dir / "summary.json").write_text(json.dumps(summaries, indent=2, sort_keys=True))
    lines = [
        "# Six-Case Qualitative Summary",
        "",
        "| Prompt | Wan runtime | Ours runtime | Side-by-side | Frame strip |",
        "|---|---:|---:|---|---|",
    ]
    for item in summaries:
        run_dir = Path(item["run_dir"])
        lines.append(
            f"| {item['prompt']} | {item['baseline_elapsed_seconds']:.1f}s | "
            f"{item['ours_elapsed_seconds']:.1f}s | "
            f"`{Path(item['side_by_side']).relative_to(run_dir.parent)}` | "
            f"`{Path(item['frame_strip']).relative_to(run_dir.parent)}` |"
        )
    (summary_dir / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
