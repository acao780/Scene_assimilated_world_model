from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rgda_pipeline.config import VideoAsPromptRunConfig
from rgda_pipeline.media import ensure_dir


@dataclass
class VideoAsPromptResult:
    video_path: Path
    metadata_path: Path
    stdout_path: Path
    stderr_path: Path
    elapsed_seconds: float

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "video_path": str(self.video_path),
            "metadata_path": str(self.metadata_path),
            "stdout_path": str(self.stdout_path),
            "stderr_path": str(self.stderr_path),
            "elapsed_seconds": self.elapsed_seconds,
        }


class VideoAsPromptRunner:
    """Runs the existing Video-As-Prompt Wan script as a subprocess."""

    def __init__(self, config: VideoAsPromptRunConfig, python_bin: str | None = None) -> None:
        self.config = config
        self.python_bin = python_bin or sys.executable

    def run(
        self,
        *,
        image_path: Path,
        ref_video_path: Path,
        prompt: str,
        prompt_mot_ref: str,
        output_video: Path,
        metadata_path: Path,
        stdout_path: Path,
        stderr_path: Path,
    ) -> VideoAsPromptResult:
        ensure_dir(output_video.parent)
        ensure_dir(stdout_path.parent)
        cmd = [
            self.python_bin,
            str(self.config.runner_script),
            "--model-dir",
            str(self.config.model_dir),
            "--image",
            str(image_path),
            "--ref-video",
            str(ref_video_path),
            "--output",
            str(output_video),
            "--output-json",
            str(metadata_path),
            "--prompt",
            prompt,
            "--prompt-mot-ref",
            prompt_mot_ref,
            "--height",
            str(self.config.height),
            "--width",
            str(self.config.width),
            "--num-frames",
            str(self.config.num_frames),
            "--guidance-scale",
            str(self.config.guidance_scale),
            "--frames-selection",
            self.config.frames_selection,
            "--offload",
            self.config.offload,
            "--fps",
            str(self.config.fps),
            "--seed",
            str(self.config.seed),
        ]

        started = time.time()
        with stdout_path.open("w") as stdout_handle, stderr_path.open("w") as stderr_handle:
            proc = subprocess.run(cmd, stdout=stdout_handle, stderr=stderr_handle, text=True)
        elapsed = time.time() - started
        if proc.returncode != 0:
            raise RuntimeError(
                f"Video-As-Prompt runner failed with code {proc.returncode}. "
                f"See {stdout_path} and {stderr_path}."
            )

        sidecar_path = metadata_path.with_suffix(".wrapper.json")
        sidecar_path.write_text(
            json.dumps(
                {
                    "stage": "video_as_prompt",
                    "command": cmd,
                    "input_image": str(image_path),
                    "ref_video": str(ref_video_path),
                    "prompt": prompt,
                    "prompt_mot_ref": prompt_mot_ref,
                    "output_video": str(output_video),
                    "elapsed_seconds": elapsed,
                    "config": self.config.to_jsonable(),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return VideoAsPromptResult(
            video_path=output_video,
            metadata_path=metadata_path,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            elapsed_seconds=elapsed,
        )
