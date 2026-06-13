from __future__ import annotations

import json
import os
import random
import errno
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from rgda_pipeline.config import WanRunConfig
from rgda_pipeline.media import ensure_dir, extract_first_frame


@dataclass
class WanBaselineResult:
    video_path: Path
    first_frame_path: Path
    metadata_path: Path
    elapsed_seconds: float

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "video_path": str(self.video_path),
            "first_frame_path": str(self.first_frame_path),
            "metadata_path": str(self.metadata_path),
            "elapsed_seconds": self.elapsed_seconds,
        }


def _set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _export_via_tmp(frames: list[Image.Image], final_path: Path, fps: int, local_tmp: str | None = None) -> None:
    from diffusers.utils import export_to_video

    ensure_dir(final_path.parent)
    tmp_root = local_tmp or os.environ.get("LOCAL_TMP") or ("/dev/shm" if os.path.isdir("/dev/shm") else "/tmp")
    fd, tmp_path = tempfile.mkstemp(prefix="wan_baseline_", suffix=final_path.suffix or ".mp4", dir=tmp_root)
    os.close(fd)
    try:
        export_to_video(frames, tmp_path, fps=fps)
        partial = final_path.with_suffix(final_path.suffix + ".partial")
        try:
            os.replace(tmp_path, partial)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            shutil.copyfile(tmp_path, partial)
            os.remove(tmp_path)
        os.replace(partial, final_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


class BaselineWanRunner:
    """Runs the stock Wan image-to-video pipeline and records its first frame."""

    def __init__(self, config: WanRunConfig) -> None:
        self.config = config

    def _build_pipeline(self):
        import torch
        from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
        from transformers import CLIPVisionModel

        model_dir = str(self.config.model_dir)
        image_encoder = CLIPVisionModel.from_pretrained(model_dir, subfolder="image_encoder", torch_dtype=torch.float32)
        vae = AutoencoderKLWan.from_pretrained(model_dir, subfolder="vae", torch_dtype=torch.float32)
        pipe = WanImageToVideoPipeline.from_pretrained(
            model_dir,
            vae=vae,
            image_encoder=image_encoder,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=self.config.offload != "none",
        )
        if self.config.offload == "none":
            pipe = pipe.to("cuda")
        elif self.config.offload == "model":
            pipe.enable_model_cpu_offload()
        elif self.config.offload == "sequential":
            pipe.enable_sequential_cpu_offload()
        else:
            raise ValueError(f"Unsupported Wan offload mode: {self.config.offload}")
        return pipe

    def _run_official_wan22(
        self,
        *,
        image_path: Path,
        prompt: str,
        output_video: Path,
        first_frame_path: Path,
        metadata_path: Path,
    ) -> WanBaselineResult:
        started = time.time()
        image_path = image_path.expanduser().resolve()
        output_video = output_video.expanduser().resolve()
        first_frame_path = first_frame_path.expanduser().resolve()
        metadata_path = metadata_path.expanduser().resolve()
        official_image_path = image_path
        with Image.open(image_path) as image:
            if image.mode != "RGB":
                official_image_path = output_video.parent / f"{image_path.stem}_rgb.jpg"
                ensure_dir(official_image_path.parent)
                image.convert("RGB").save(official_image_path, quality=95)
        repo_dir = Path(os.environ.get("WAN22_REPO_DIR", "")).expanduser()
        if not repo_dir.exists():
            raise FileNotFoundError(
                "This Wan model is in official Wan2.2 format, not Diffusers format. "
                "Set WAN22_REPO_DIR to a clone of https://github.com/Wan-Video/Wan2.2."
            )

        ensure_dir(output_video.parent)
        size = os.environ.get("WAN22_SIZE", f"{self.config.width}*{self.config.height}")
        cmd = [
            os.environ.get("WAN22_PYTHON", sys.executable),
            str(repo_dir / "generate.py"),
            "--task",
            os.environ.get("WAN22_TASK", "ti2v-5B"),
            "--size",
            size,
            "--ckpt_dir",
            str(self.config.model_dir),
            "--offload_model",
            "True" if self.config.offload != "none" else "False",
            "--convert_model_dtype",
            "--t5_cpu",
            "--image",
            str(official_image_path),
            "--prompt",
            prompt,
            "--frame_num",
            str(self.config.num_frames),
            "--sample_steps",
            str(self.config.num_inference_steps),
            "--base_seed",
            str(self.config.seed),
            "--save_file",
            str(output_video),
        ]
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{repo_dir}:{env.get('PYTHONPATH', '')}"
        proc = subprocess.run(cmd, cwd=str(repo_dir), env=env, text=True, capture_output=True)
        log_path = metadata_path.with_suffix(".wan22.log")
        log_path.write_text(
            "COMMAND:\n"
            + " ".join(cmd)
            + "\n\nSTDOUT:\n"
            + proc.stdout
            + "\n\nSTDERR:\n"
            + proc.stderr
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Official Wan2.2 generation failed with code {proc.returncode}. See {log_path}")

        extract_first_frame(output_video, first_frame_path)
        elapsed = time.time() - started
        metadata = {
            "stage": "wan_baseline",
            "backend": "official_wan22",
            "input_image": str(image_path),
            "prompt": prompt,
            "output_video": str(output_video),
            "first_frame": str(first_frame_path),
            "elapsed_seconds": elapsed,
            "command": cmd,
            "log": str(log_path),
            "config": self.config.to_jsonable(),
        }
        ensure_dir(metadata_path.parent)
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))
        return WanBaselineResult(
            video_path=output_video,
            first_frame_path=first_frame_path,
            metadata_path=metadata_path,
            elapsed_seconds=elapsed,
        )

    def run(
        self,
        *,
        image_path: Path,
        prompt: str,
        output_video: Path,
        first_frame_path: Path,
        metadata_path: Path,
    ) -> WanBaselineResult:
        if not (self.config.model_dir / "model_index.json").exists():
            return self._run_official_wan22(
                image_path=image_path,
                prompt=prompt,
                output_video=output_video,
                first_frame_path=first_frame_path,
                metadata_path=metadata_path,
            )

        import torch

        started = time.time()
        _set_seed(self.config.seed)
        pipe = self._build_pipeline()
        image = Image.open(image_path).convert("RGB")
        generator_device = "cuda" if torch.cuda.is_available() else "cpu"
        generator = torch.Generator(device=generator_device).manual_seed(self.config.seed)

        kwargs: dict[str, Any] = {
            "image": image,
            "prompt": prompt,
            "height": self.config.height,
            "width": self.config.width,
            "num_frames": self.config.num_frames,
            "num_inference_steps": self.config.num_inference_steps,
            "guidance_scale": self.config.guidance_scale,
            "generator": generator,
            "output_type": "pil",
        }
        if self.config.negative_prompt:
            kwargs["negative_prompt"] = self.config.negative_prompt

        frames = pipe(**kwargs).frames[0]
        _export_via_tmp(frames, output_video, fps=self.config.fps)
        ensure_dir(first_frame_path.parent)
        frames[0].save(first_frame_path)
        elapsed = time.time() - started

        ensure_dir(metadata_path.parent)
        metadata = {
            "stage": "wan_baseline",
            "input_image": str(image_path),
            "prompt": prompt,
            "output_video": str(output_video),
            "first_frame": str(first_frame_path),
            "elapsed_seconds": elapsed,
            "config": self.config.to_jsonable(),
        }
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True))
        return WanBaselineResult(
            video_path=output_video,
            first_frame_path=first_frame_path,
            metadata_path=metadata_path,
            elapsed_seconds=elapsed,
        )
