#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rgda_pipeline.config import VideoAsPromptRunConfig, WanRunConfig
from rgda_pipeline.media import copy_input_file, ensure_dir, timestamp_run_name, write_json
from rgda_pipeline.vap_runner import VideoAsPromptRunner
from rgda_pipeline.wan_baseline import BaselineWanRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a direct qualitative comparison: Wan2.2 image-to-video baseline versus "
            "Video-as-Prompt with a provided retrieved/reference video."
        )
    )
    parser.add_argument("--image", required=True, type=Path, help="Input image path")
    parser.add_argument("--ref-video", required=True, type=Path, help="Retrieved/reference video path")
    parser.add_argument("--prompt", required=True, help="Text prompt")
    parser.add_argument("--ref-caption", help="Caption for the retrieved/reference video")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "outputs" / "qualitative_comparisons")
    parser.add_argument("--run-name", help="Optional deterministic run folder name")

    parser.add_argument("--wan-model-dir", required=True, type=Path)
    parser.add_argument("--vap-model-dir", required=True, type=Path)
    parser.add_argument("--vap-runner-script", type=Path, default=REPO_ROOT / "scripts" / "run_vap_wan_demo.py")
    parser.add_argument("--python-bin", default=sys.executable, help="Python executable for the VAP subprocess")

    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--wan-height", type=int, help="Wan2.2 baseline height; defaults to --height")
    parser.add_argument("--wan-width", type=int, help="Wan2.2 baseline width; defaults to --width")
    parser.add_argument("--vap-height", type=int, help="Video-as-Prompt height; defaults to --height")
    parser.add_argument("--vap-width", type=int, help="Video-as-Prompt width; defaults to --width")
    parser.add_argument("--num-frames", type=int, default=25)
    parser.add_argument("--wan-num-inference-steps", type=int, default=20)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wan-offload", choices=["none", "model", "sequential"], default="sequential")
    parser.add_argument("--vap-offload", choices=["none", "model", "sequential"], default="sequential")
    parser.add_argument("--frames-selection", choices=["first", "evenly", "random"], default="evenly")
    parser.add_argument("--negative-prompt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = ensure_dir(args.output_root.expanduser().resolve() / (args.run_name or timestamp_run_name("direct_vap")))
    inputs_dir = ensure_dir(run_dir / "inputs")
    baseline_dir = ensure_dir(run_dir / "wan22_baseline")
    ours_dir = ensure_dir(run_dir / "ours_vap")

    staged_image = copy_input_file(args.image.expanduser().resolve(), inputs_dir / args.image.name)
    staged_ref_video = copy_input_file(args.ref_video.expanduser().resolve(), inputs_dir / args.ref_video.name)
    ref_caption = args.ref_caption or args.prompt
    (inputs_dir / "prompt.txt").write_text(args.prompt)
    (inputs_dir / "reference_caption.txt").write_text(ref_caption)

    wan_height = args.wan_height or args.height
    wan_width = args.wan_width or args.width
    vap_height = args.vap_height or args.height
    vap_width = args.vap_width or args.width

    wan_config = WanRunConfig(
        model_dir=args.wan_model_dir.expanduser().resolve(),
        height=wan_height,
        width=wan_width,
        num_frames=args.num_frames,
        num_inference_steps=args.wan_num_inference_steps,
        guidance_scale=args.guidance_scale,
        fps=args.fps,
        seed=args.seed,
        offload=args.wan_offload,
        negative_prompt=args.negative_prompt,
    )
    vap_config = VideoAsPromptRunConfig(
        model_dir=args.vap_model_dir.expanduser().resolve(),
        runner_script=args.vap_runner_script.expanduser().resolve(),
        height=vap_height,
        width=vap_width,
        num_frames=args.num_frames,
        guidance_scale=args.guidance_scale,
        frames_selection=args.frames_selection,
        offload=args.vap_offload,
        fps=args.fps,
        seed=args.seed,
    )

    baseline_result = BaselineWanRunner(wan_config).run(
        image_path=staged_image,
        prompt=args.prompt,
        output_video=baseline_dir / "wan22_baseline.mp4",
        first_frame_path=baseline_dir / "wan22_baseline_first_frame.png",
        metadata_path=baseline_dir / "wan22_baseline.json",
    )

    ours_result = VideoAsPromptRunner(vap_config, python_bin=args.python_bin).run(
        image_path=staged_image,
        ref_video_path=staged_ref_video,
        prompt=args.prompt,
        prompt_mot_ref=ref_caption,
        output_video=ours_dir / "ours_vap.mp4",
        metadata_path=ours_dir / "ours_vap.json",
        stdout_path=ours_dir / "ours_vap_stdout.log",
        stderr_path=ours_dir / "ours_vap_stderr.log",
    )

    manifest = {
        "run_dir": str(run_dir),
        "prompt": args.prompt,
        "reference_caption": ref_caption,
        "input_image": str(staged_image),
        "reference_video": str(staged_ref_video),
        "baseline_wan22": baseline_result.to_jsonable(),
        "ours_vap": ours_result.to_jsonable(),
        "wan_config": wan_config.to_jsonable(),
        "vap_config": vap_config.to_jsonable(),
        "comparison_note": (
            "Wan2.2 baseline uses only the input image and prompt. Ours uses the same input image and prompt, "
            "plus the provided retrieved/reference video as the Video-as-Prompt observation trajectory."
        ),
    }
    write_json(run_dir / "run_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
