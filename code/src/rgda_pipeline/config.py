from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class WanRunConfig:
    model_dir: Path
    height: int = 480
    width: int = 832
    num_frames: int = 25
    num_inference_steps: int = 40
    guidance_scale: float = 5.0
    fps: int = 16
    seed: int = 42
    offload: str = "sequential"
    negative_prompt: str | None = None

    def to_jsonable(self) -> dict:
        payload = asdict(self)
        payload["model_dir"] = str(self.model_dir)
        return payload


@dataclass
class VideoAsPromptRunConfig:
    model_dir: Path
    runner_script: Path
    height: int = 480
    width: int = 832
    num_frames: int = 25
    guidance_scale: float = 5.0
    frames_selection: str = "evenly"
    offload: str = "sequential"
    fps: int = 16
    seed: int = 42

    def to_jsonable(self) -> dict:
        payload = asdict(self)
        payload["model_dir"] = str(self.model_dir)
        payload["runner_script"] = str(self.runner_script)
        return payload


@dataclass
class RetrievalConfig:
    index_dir: Path
    openvid_root: Path | None = None
    manifest_path: Path | None = None
    auto_build_index: bool = False
    top_k: int = 1
    max_videos: int | None = None
    batch_size: int = 4
    device: str = "cuda"
    languagebind_cache_dir: Path | None = None
    languagebind_video_type: str = "LanguageBind_Video_FT"
    languagebind_image_type: str = "LanguageBind_Image"
    languagebind_tokenizer: str = "lb203/LanguageBind_Image"
    query_text_weight: float = 0.5
    query_image_weight: float = 0.5

    def to_jsonable(self) -> dict:
        payload = asdict(self)
        for key in ("index_dir", "openvid_root", "manifest_path", "languagebind_cache_dir"):
            if payload[key] is not None:
                payload[key] = str(payload[key])
        return payload
