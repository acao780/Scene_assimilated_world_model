from __future__ import annotations

import os
import tempfile
from hashlib import sha1
from pathlib import Path

import numpy as np


class LanguageBindTextVideoEmbedder:
    """Thin wrapper around the official LanguageBind text/video API.

    Imports are intentionally lazy so the rest of the codebase can be linted and
    dry-run on machines that do not have the LanguageBind repository installed.
    """

    def __init__(
        self,
        *,
        video_clip_type: str = "LanguageBind_Video_FT",
        image_clip_type: str = "LanguageBind_Image",
        tokenizer_name: str = "lb203/LanguageBind_Image",
        cache_dir: Path | None = None,
        device: str = "cuda",
    ) -> None:
        import torch
        import transformers.models.clip.modeling_clip as clip_modeling
        from transformers.modeling_attn_mask_utils import _prepare_4d_attention_mask

        if not hasattr(clip_modeling, "_expand_mask"):
            clip_modeling._expand_mask = _prepare_4d_attention_mask

        from languagebind import (
            LanguageBind,
            LanguageBindImage,
            LanguageBindImageProcessor,
            LanguageBindImageTokenizer,
            LanguageBindVideo,
            LanguageBindVideoProcessor,
            LanguageBindVideoTokenizer,
            to_device,
            transform_dict,
        )

        self.torch = torch
        self.to_device = to_device
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.cache_dir = str(cache_dir) if cache_dir is not None else None
        self.direct_video_model = False
        self.direct_image_model = False
        self.image_model = None
        self.image_processor = None
        self.image_transform = None
        rgb_cache_root = Path(self.cache_dir).expanduser() if self.cache_dir is not None else Path(tempfile.gettempdir())
        self.rgb_image_cache_dir = rgb_cache_root / "languagebind_rgb_inputs"

        candidate_path = Path(video_clip_type).expanduser()
        if not candidate_path.exists():
            model_root = os.environ.get("LANGUAGEBIND_MODEL_ROOT")
            if model_root:
                rooted = Path(model_root).expanduser() / video_clip_type
                if rooted.exists():
                    candidate_path = rooted

        if candidate_path.exists():
            self.direct_video_model = True
            self.model = LanguageBindVideo.from_pretrained(str(candidate_path)).to(self.device)
            self.model.eval()
            self.tokenizer = LanguageBindVideoTokenizer.from_pretrained(str(candidate_path))
            self.video_processor = LanguageBindVideoProcessor(self.model.config, self.tokenizer)
        else:
            self.clip_type = {"video": video_clip_type, "image": image_clip_type}
            self.model = LanguageBind(clip_type=self.clip_type, cache_dir=self.cache_dir).to(self.device)
            self.model.eval()
            self.tokenizer = LanguageBindImageTokenizer.from_pretrained(
                tokenizer_name,
                cache_dir=str(cache_dir / "tokenizer_cache") if cache_dir is not None else None,
            )
            self.video_transform = transform_dict["video"](self.model.modality_config["video"])
            self.image_transform = transform_dict["image"](self.model.modality_config["image"])

        image_candidate_path = Path(image_clip_type).expanduser()
        if not image_candidate_path.exists():
            model_root = os.environ.get("LANGUAGEBIND_MODEL_ROOT")
            if model_root:
                rooted = Path(model_root).expanduser() / image_clip_type
                if rooted.exists():
                    image_candidate_path = rooted

        if image_candidate_path.exists():
            self.direct_image_model = True
            self.image_model = LanguageBindImage.from_pretrained(str(image_candidate_path)).to(self.device)
            self.image_model.eval()
            self.image_processor = LanguageBindImageProcessor(self.image_model.config)

    @staticmethod
    def _normalize(array: np.ndarray) -> np.ndarray:
        denom = np.linalg.norm(array, axis=1, keepdims=True).clip(min=1e-12)
        return (array / denom).astype("float32")

    def _rgb_image_paths(self, image_paths: list[str]) -> list[str]:
        from PIL import Image

        rgb_paths: list[str] = []
        self.rgb_image_cache_dir.mkdir(parents=True, exist_ok=True)
        for image_path in image_paths:
            path = Path(image_path)
            with Image.open(path) as image:
                if image.mode == "RGB":
                    rgb_paths.append(str(path))
                    continue
                stat = path.stat()
                key = sha1(f"{path.resolve()}:{stat.st_mtime_ns}:{stat.st_size}".encode("utf-8")).hexdigest()
                rgb_path = self.rgb_image_cache_dir / f"{key}.jpg"
                if not rgb_path.exists():
                    image.convert("RGB").save(rgb_path, quality=95)
                rgb_paths.append(str(rgb_path))
        return rgb_paths

    def encode_text(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype="float32")
        if self.direct_video_model:
            inputs = self.to_device(
                self.video_processor(text=texts, return_tensors="pt"),
                self.device,
            )
            with self.torch.no_grad():
                embeddings = self.model.get_text_features(**inputs)
            return self._normalize(embeddings.detach().float().cpu().numpy())

        inputs = {
            "language": self.to_device(
                self.tokenizer(texts, max_length=77, padding="max_length", truncation=True, return_tensors="pt"),
                self.device,
            )
        }
        with self.torch.no_grad():
            embeddings = self.model(inputs)["language"]
        return self._normalize(embeddings.detach().float().cpu().numpy())

    def encode_videos(self, video_paths: list[str]) -> np.ndarray:
        if not video_paths:
            return np.empty((0, 0), dtype="float32")
        if self.direct_video_model:
            inputs = self.to_device(
                self.video_processor(images=video_paths, return_tensors="pt"),
                self.device,
            )
            with self.torch.no_grad():
                embeddings = self.model.get_image_features(**inputs)
            return self._normalize(embeddings.detach().float().cpu().numpy())

        inputs = {"video": self.to_device(self.video_transform(video_paths), self.device)}
        with self.torch.no_grad():
            embeddings = self.model(inputs)["video"]
        return self._normalize(embeddings.detach().float().cpu().numpy())

    def encode_images(self, image_paths: list[str]) -> np.ndarray:
        if not image_paths:
            return np.empty((0, 0), dtype="float32")
        image_paths = self._rgb_image_paths(image_paths)
        if self.direct_image_model and self.image_model is not None and self.image_processor is not None:
            inputs = self.to_device(
                self.image_processor(images=image_paths, return_tensors="pt"),
                self.device,
            )
            with self.torch.no_grad():
                embeddings = self.image_model.get_image_features(**inputs)
            return self._normalize(embeddings.detach().float().cpu().numpy())

        if self.image_transform is None:
            raise RuntimeError("LanguageBind image encoder is not initialized.")

        inputs = {"image": self.to_device(self.image_transform(image_paths), self.device)}
        with self.torch.no_grad():
            embeddings = self.model(inputs)["image"]
        return self._normalize(embeddings.detach().float().cpu().numpy())
