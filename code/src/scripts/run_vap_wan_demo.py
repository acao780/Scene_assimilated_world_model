#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image
from transformers import CLIPVisionModel

from diffusers import AutoencoderKLWan, WanImageToVideoMOTPipeline, WanTransformer3DMOTModel
from diffusers.utils import export_to_video, load_video


WAN_OFFICIAL_PROMPT = (
    "A young woman with curly hair, wearing a green hijab and a floral dress, plays a violin in front "
    "of a vintage green car on a tree-lined street. She executes a swift counter-clockwise turn to face "
    "the camera. During the turn, a brilliant shower of golden, sparkling particles erupts and "
    "momentarily obscures her figure. As the particles fade, she is revealed to have seamlessly "
    "transformed into a Labubu toy character. This new figure, now with the toy's signature large ears, "
    "big eyes, and toothy grin, maintains the original pose and continues playing the violin. The "
    "character's clothing—the green hijab, floral dress, and black overcoat—remains identical to the "
    "woman's. Throughout this transition, the camera stays static, and the street-side environment "
    "remains completely consistent."
)

WAN_OFFICIAL_PROMPT_MOT_REF = (
    "A man stands with his back to the camera on a dirt path overlooking sun-drenched, rolling green tea "
    "plantations. He wears a blue and green plaid shirt, dark pants, and white shoes. As he turns to face "
    "the camera and spreads his arms, a brief, magical burst of sparkling golden light particles envelops "
    "him. Through this shimmer, he seamlessly transforms into a Labubu toy character. His head morphs into "
    "the iconic large, furry-eared head of the toy, featuring a wide grin with pointed teeth and red cheek "
    "markings. The character retains the man's original plaid shirt and clothing, which now fit its "
    "stylized, cartoonish body. The camera remains static throughout the transformation, positioned low "
    "among the tea bushes, maintaining a consistent view of the subject and the expansive scenery."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a Video-As-Prompt Wan2.1 baseline demo.")
    parser.add_argument("--model-dir", required=True, help="Local path to ByteDance/Video-As-Prompt-Wan2.1-14B")
    parser.add_argument("--image", required=True, help="Reference image path")
    parser.add_argument("--ref-video", required=True, help="Reference motion video path")
    parser.add_argument("--output", required=True, help="Output mp4 path")
    parser.add_argument("--output-json", help="Optional metadata json path")
    parser.add_argument("--prompt", default=WAN_OFFICIAL_PROMPT)
    parser.add_argument("--prompt-mot-ref", default=WAN_OFFICIAL_PROMPT_MOT_REF)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num-frames", type=int, default=25)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--frames-selection", choices=["first", "evenly", "random"], default="evenly")
    parser.add_argument("--offload", choices=["none", "model", "sequential"], default="sequential")
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-tmp", default=None, help="Temp dir for mp4 export")
    return parser.parse_args()


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def select_frames(video_frames: List[Image.Image], num: int, mode: str) -> List[Image.Image]:
    if len(video_frames) == 0:
        return []
    if mode == "first":
        return video_frames[:num]
    if mode == "evenly":
        idx = torch.linspace(0, len(video_frames) - 1, num).long().tolist()
        return [video_frames[i] for i in idx]
    if mode == "random":
        if len(video_frames) <= num:
            return video_frames
        start = random.randint(0, len(video_frames) - num)
        return video_frames[start : start + num]
    raise ValueError(f"Unsupported frame selection mode: {mode}")


def export_via_tmp(frames: List[Image.Image], final_path: Path, fps: int, local_tmp: str | None) -> None:
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_root = local_tmp or os.environ.get("LOCAL_TMP") or ("/dev/shm" if os.path.isdir("/dev/shm") else "/tmp")
    fd, tmp_path = tempfile.mkstemp(prefix="vap_", suffix=final_path.suffix or ".mp4", dir=tmp_root)
    os.close(fd)
    try:
        export_to_video(frames, tmp_path, fps=fps)
        partial = final_path.with_suffix(final_path.suffix + ".partial")
        os.replace(tmp_path, partial)
        os.replace(partial, final_path)
    finally:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except FileNotFoundError:
            pass


def build_pipeline(model_dir: str, offload: str) -> WanImageToVideoMOTPipeline:
    image_encoder = CLIPVisionModel.from_pretrained(model_dir, subfolder="image_encoder", torch_dtype=torch.float32)
    vae = AutoencoderKLWan.from_pretrained(model_dir, subfolder="vae", torch_dtype=torch.float32)
    transformer = WanTransformer3DMOTModel.from_pretrained(model_dir, subfolder="transformer", torch_dtype=torch.bfloat16)

    if offload == "none":
        pipe = WanImageToVideoMOTPipeline.from_pretrained(
            model_dir,
            vae=vae,
            image_encoder=image_encoder,
            transformer=transformer,
            torch_dtype=torch.bfloat16,
        ).to("cuda")
        return pipe

    pipe = WanImageToVideoMOTPipeline.from_pretrained(
        model_dir,
        vae=vae,
        image_encoder=image_encoder,
        transformer=transformer,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    if offload == "model":
        pipe.enable_model_cpu_offload()
    else:
        pipe.enable_sequential_cpu_offload()
    return pipe


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    model_dir = Path(args.model_dir).expanduser().resolve()
    image_path = Path(args.image).expanduser().resolve()
    ref_video_path = Path(args.ref_video).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    output_json = Path(args.output_json).expanduser().resolve() if args.output_json else None

    started_at = time.time()
    pipe = build_pipeline(str(model_dir), args.offload)
    ref_video = load_video(str(ref_video_path))
    image = Image.open(image_path).convert("RGB")
    ref_frames = select_frames(ref_video, num=args.num_frames, mode=args.frames_selection)

    output_frames = pipe(
        image=image,
        ref_videos=[ref_frames],
        prompt=args.prompt,
        prompt_mot_ref=[args.prompt_mot_ref],
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        frames_selection=args.frames_selection,
        guidance_scale=args.guidance_scale,
        output_type="pil",
    ).frames[0]

    export_via_tmp(output_frames, output_path, fps=args.fps, local_tmp=args.local_tmp)
    duration = time.time() - started_at

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps(
                {
                    "model_dir": str(model_dir),
                    "image": str(image_path),
                    "ref_video": str(ref_video_path),
                    "output": str(output_path),
                    "height": args.height,
                    "width": args.width,
                    "num_frames": args.num_frames,
                    "guidance_scale": args.guidance_scale,
                    "frames_selection": args.frames_selection,
                    "offload": args.offload,
                    "fps": args.fps,
                    "seed": args.seed,
                    "elapsed_seconds": duration,
                },
                indent=2,
            )
        )

    print(json.dumps({"output": str(output_path), "elapsed_seconds": duration}, indent=2))


if __name__ == "__main__":
    main()
