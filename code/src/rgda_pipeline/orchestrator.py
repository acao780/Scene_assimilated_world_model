from __future__ import annotations

from pathlib import Path
from typing import Any

from rgda_pipeline.config import RetrievalConfig, VideoAsPromptRunConfig, WanRunConfig
from rgda_pipeline.languagebind_embedder import LanguageBindTextVideoEmbedder
from rgda_pipeline.media import copy_input_file, ensure_dir, timestamp_run_name, write_json
from rgda_pipeline.openvid import discover_openvid_entries
from rgda_pipeline.retrieval import OpenVidIndex, build_openvid_index
from rgda_pipeline.vap_runner import VideoAsPromptRunner
from rgda_pipeline.wan_baseline import BaselineWanRunner


def _make_embedder(config: RetrievalConfig) -> LanguageBindTextVideoEmbedder:
    return LanguageBindTextVideoEmbedder(
        video_clip_type=config.languagebind_video_type,
        image_clip_type=config.languagebind_image_type,
        tokenizer_name=config.languagebind_tokenizer,
        cache_dir=config.languagebind_cache_dir,
        device=config.device,
    )


def _ensure_index(config: RetrievalConfig, embedder: LanguageBindTextVideoEmbedder) -> OpenVidIndex:
    entries_path = config.index_dir / "entries.jsonl"
    embeddings_path = config.index_dir / "video_embeddings.npy"
    if entries_path.exists() and embeddings_path.exists():
        return OpenVidIndex.load(config.index_dir)

    if not config.auto_build_index:
        raise FileNotFoundError(
            f"OpenVid index not found at {config.index_dir}. Run scripts/build_openvid_languagebind_index.py "
            "first, or pass --auto-build-index with --openvid-root."
        )
    if config.openvid_root is None:
        raise ValueError("--auto-build-index requires --openvid-root")

    entries = discover_openvid_entries(
        root=config.openvid_root,
        metadata_path=config.manifest_path,
        max_videos=config.max_videos,
    )
    build_openvid_index(entries=entries, index_dir=config.index_dir, embedder=embedder, batch_size=config.batch_size)
    return OpenVidIndex.load(config.index_dir)


def run_pipeline(
    *,
    input_image: Path,
    prompt: str,
    output_root: Path,
    retrieval_config: RetrievalConfig,
    wan_config: WanRunConfig,
    vap_config: VideoAsPromptRunConfig,
    run_name: str | None = None,
    python_bin: str | None = None,
) -> dict[str, Any]:
    run_dir = ensure_dir(output_root / (run_name or timestamp_run_name()))
    inputs_dir = ensure_dir(run_dir / "inputs")
    retrieval_dir = ensure_dir(run_dir / "retrieval")
    baseline_dir = ensure_dir(run_dir / "baseline_wan")
    vap_dir = ensure_dir(run_dir / "video_as_prompt")

    staged_image = copy_input_file(input_image.expanduser().resolve(), inputs_dir / input_image.name)
    (inputs_dir / "prompt.txt").write_text(prompt)

    embedder = _make_embedder(retrieval_config)
    index = _ensure_index(retrieval_config, embedder)
    retrieval_results = index.search(
        prompt=prompt,
        query_image_path=staged_image,
        query_text_weight=retrieval_config.query_text_weight,
        query_image_weight=retrieval_config.query_image_weight,
        embedder=embedder,
        top_k=retrieval_config.top_k,
    )
    if not retrieval_results:
        raise RuntimeError("LanguageBind retrieval returned no OpenVid candidates.")
    selected = retrieval_results[0]
    retrieval_json = retrieval_dir / "languagebind_retrieval.json"
    write_json(
        retrieval_json,
        {
            "query_prompt": prompt,
            "query_image": str(staged_image),
            "top_k": retrieval_config.top_k,
            "selected": selected.to_jsonable(),
            "results": [result.to_jsonable() for result in retrieval_results],
            "retrieval_config": retrieval_config.to_jsonable(),
        },
    )

    baseline_result = BaselineWanRunner(wan_config).run(
        image_path=staged_image,
        prompt=prompt,
        output_video=baseline_dir / "wan_baseline.mp4",
        first_frame_path=baseline_dir / "wan_baseline_first_frame.png",
        metadata_path=baseline_dir / "wan_baseline.json",
    )

    ref_caption = selected.entry.caption or prompt
    vap_result = VideoAsPromptRunner(vap_config, python_bin=python_bin).run(
        image_path=baseline_result.first_frame_path,
        ref_video_path=Path(selected.entry.video_path),
        prompt=prompt,
        prompt_mot_ref=ref_caption,
        output_video=vap_dir / "vap_result.mp4",
        metadata_path=vap_dir / "vap_result.json",
        stdout_path=vap_dir / "vap_stdout.log",
        stderr_path=vap_dir / "vap_stderr.log",
    )

    manifest = {
        "run_dir": str(run_dir),
        "input_image": str(staged_image),
        "prompt": prompt,
        "retrieval": {
            "json": str(retrieval_json),
            "selected": selected.to_jsonable(),
        },
        "baseline_wan": baseline_result.to_jsonable(),
        "video_as_prompt": vap_result.to_jsonable(),
        "wan_config": wan_config.to_jsonable(),
        "vap_config": vap_config.to_jsonable(),
    }
    write_json(run_dir / "run_manifest.json", manifest)
    return manifest
