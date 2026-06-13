#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rgda_pipeline.config import RetrievalConfig, VideoAsPromptRunConfig, WanRunConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run RGDA OpenVid automation: input image + prompt -> LanguageBind OpenVid retrieval -> "
            "baseline Wan -> Video-As-Prompt with the baseline first frame and retrieved video."
        )
    )
    parser.add_argument("--image", required=True, type=Path, help="Input image path")
    parser.add_argument("--prompt", help="Text prompt")
    parser.add_argument("--prompt-file", type=Path, help="Read prompt from a text file")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "outputs" / "rgda_openvid_runs")
    parser.add_argument("--run-name", help="Optional deterministic run folder name")

    parser.add_argument("--openvid-index-dir", required=True, type=Path)
    parser.add_argument("--openvid-root", type=Path, help="OpenVid root; required only when auto-building index")
    parser.add_argument("--openvid-manifest", type=Path, help="Optional OpenVid metadata file")
    parser.add_argument("--auto-build-index", action="store_true")
    parser.add_argument("--retrieval-top-k", type=int, default=1)
    parser.add_argument("--max-index-videos", type=int, help="Optional cap for index auto-build smoke tests")
    parser.add_argument("--retrieval-batch-size", type=int, default=4)
    parser.add_argument("--languagebind-device", default="cuda")
    parser.add_argument("--languagebind-cache-dir", type=Path)
    parser.add_argument("--languagebind-video-type", default="LanguageBind_Video_FT")
    parser.add_argument("--languagebind-image-type", default="LanguageBind_Image")
    parser.add_argument("--languagebind-tokenizer", default="lb203/LanguageBind_Image")
    parser.add_argument("--query-text-weight", type=float, default=0.5)
    parser.add_argument("--query-image-weight", type=float, default=0.5)

    parser.add_argument(
        "--wan-model-dir",
        type=Path,
        help="Optional baseline Wan model directory. Defaults to --vap-model-dir for same-family comparisons.",
    )
    parser.add_argument("--vap-model-dir", required=True, type=Path)
    parser.add_argument("--vap-runner-script", type=Path, default=REPO_ROOT / "scripts" / "run_vap_wan_demo.py")
    parser.add_argument("--python-bin", default=sys.executable, help="Python executable for the VAP subprocess")

    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num-frames", type=int, default=25)
    parser.add_argument("--wan-num-inference-steps", type=int, default=40)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wan-offload", choices=["none", "model", "sequential"], default="sequential")
    parser.add_argument("--vap-offload", choices=["none", "model", "sequential"], default="sequential")
    parser.add_argument("--frames-selection", choices=["first", "evenly", "random"], default="evenly")
    parser.add_argument("--negative-prompt")
    return parser.parse_args()


def resolve_prompt(args: argparse.Namespace) -> str:
    if args.prompt:
        return args.prompt
    if args.prompt_file:
        return args.prompt_file.read_text().strip()
    env_prompt = os.environ.get("PROMPT")
    if env_prompt:
        return env_prompt
    raise SystemExit("Provide --prompt, --prompt-file, or PROMPT in the environment.")


def main() -> None:
    args = parse_args()
    prompt = resolve_prompt(args)
    from rgda_pipeline.orchestrator import run_pipeline

    retrieval_config = RetrievalConfig(
        index_dir=args.openvid_index_dir.expanduser().resolve(),
        openvid_root=args.openvid_root.expanduser().resolve() if args.openvid_root else None,
        manifest_path=args.openvid_manifest.expanduser().resolve() if args.openvid_manifest else None,
        auto_build_index=args.auto_build_index,
        top_k=args.retrieval_top_k,
        max_videos=args.max_index_videos,
        batch_size=args.retrieval_batch_size,
        device=args.languagebind_device,
        languagebind_cache_dir=args.languagebind_cache_dir.expanduser().resolve()
        if args.languagebind_cache_dir
        else None,
        languagebind_video_type=args.languagebind_video_type,
        languagebind_image_type=args.languagebind_image_type,
        languagebind_tokenizer=args.languagebind_tokenizer,
        query_text_weight=args.query_text_weight,
        query_image_weight=args.query_image_weight,
    )
    wan_model_dir = (args.wan_model_dir or args.vap_model_dir).expanduser().resolve()
    wan_config = WanRunConfig(
        model_dir=wan_model_dir,
        height=args.height,
        width=args.width,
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
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        guidance_scale=args.guidance_scale,
        frames_selection=args.frames_selection,
        offload=args.vap_offload,
        fps=args.fps,
        seed=args.seed,
    )
    manifest = run_pipeline(
        input_image=args.image.expanduser().resolve(),
        prompt=prompt,
        output_root=args.output_root.expanduser().resolve(),
        retrieval_config=retrieval_config,
        wan_config=wan_config,
        vap_config=vap_config,
        run_name=args.run_name,
        python_bin=args.python_bin,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
