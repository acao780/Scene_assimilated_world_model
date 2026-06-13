from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rgda_pipeline.languagebind_embedder import LanguageBindTextVideoEmbedder
from rgda_pipeline.openvid import OpenVidEntry, load_entries_jsonl, save_entries_jsonl


@dataclass
class RetrievalResult:
    entry: OpenVidEntry
    score: float
    rank: int

    def to_jsonable(self) -> dict:
        return {
            "rank": self.rank,
            "score": self.score,
            "video_path": self.entry.video_path,
            "caption": self.entry.caption,
            "source_id": self.entry.source_id,
            "metadata": self.entry.metadata,
        }


def build_openvid_index(
    *,
    entries: list[OpenVidEntry],
    index_dir: Path,
    embedder: LanguageBindTextVideoEmbedder,
    batch_size: int = 4,
    skip_errors: bool = False,
) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    partial_dir = index_dir / "_partial_batches"
    partial_dir.mkdir(parents=True, exist_ok=True)
    written_entry_chunks: list[Path] = []
    written_vector_chunks: list[Path] = []
    skipped: list[dict[str, str]] = []

    for start in range(0, len(entries), batch_size):
        batch = entries[start : start + batch_size]
        end = start + len(batch)
        chunk_stem = f"batch_{start:09d}_{end:09d}"
        vector_path = partial_dir / f"{chunk_stem}.npy"
        entry_path = partial_dir / f"{chunk_stem}.jsonl"

        if vector_path.exists() and entry_path.exists():
            written_vector_chunks.append(vector_path)
            written_entry_chunks.append(entry_path)
            continue

        encoded_entries: list[OpenVidEntry] = []
        encoded_vectors: list[np.ndarray] = []
        try:
            encoded_vectors.append(embedder.encode_videos([entry.video_path for entry in batch]))
            encoded_entries.extend(batch)
        except Exception as exc:
            if not skip_errors:
                raise
            for entry in batch:
                try:
                    encoded_vectors.append(embedder.encode_videos([entry.video_path]))
                    encoded_entries.append(entry)
                except Exception as item_exc:  # pragma: no cover - depends on media codecs
                    skipped.append(
                        {
                            "video_path": entry.video_path,
                            "source_id": entry.source_id,
                            "error": str(item_exc),
                        }
                    )
            if not encoded_vectors:
                continue

        chunk_vectors = np.concatenate(encoded_vectors, axis=0).astype("float32")
        np.save(vector_path, chunk_vectors)
        save_entries_jsonl(encoded_entries, entry_path)
        written_vector_chunks.append(vector_path)
        written_entry_chunks.append(entry_path)

    if not written_vector_chunks:
        raise RuntimeError("No OpenVid videos were encoded; cannot build an empty index.")

    vectors: list[np.ndarray] = [np.load(path) for path in written_vector_chunks]
    indexed_entries: list[OpenVidEntry] = []
    for path in written_entry_chunks:
        indexed_entries.extend(load_entries_jsonl(path))

    embeddings = np.concatenate(vectors, axis=0).astype("float32")
    np.save(index_dir / "video_embeddings.npy", embeddings)
    save_entries_jsonl(indexed_entries, index_dir / "entries.jsonl")
    (index_dir / "index_config.json").write_text(
        json.dumps(
            {
                "embedding_file": "video_embeddings.npy",
                "entries_file": "entries.jsonl",
                "count": len(indexed_entries),
                "metric": "cosine",
                "normalized": True,
                "requested_count": len(entries),
                "skipped_count": len(skipped),
            },
            indent=2,
            sort_keys=True,
        )
    )
    if skipped:
        (index_dir / "skipped_videos.json").write_text(json.dumps(skipped, indent=2, sort_keys=True))


class OpenVidIndex:
    def __init__(self, *, entries: list[OpenVidEntry], embeddings: np.ndarray) -> None:
        if len(entries) != embeddings.shape[0]:
            raise ValueError(f"Entry count {len(entries)} does not match embedding rows {embeddings.shape[0]}")
        self.entries = entries
        self.embeddings = embeddings.astype("float32")

    @classmethod
    def load(cls, index_dir: Path) -> "OpenVidIndex":
        index_dir = index_dir.expanduser().resolve()
        entries_path = index_dir / "entries.jsonl"
        embeddings_path = index_dir / "video_embeddings.npy"
        if not entries_path.exists() or not embeddings_path.exists():
            raise FileNotFoundError(
                f"Missing OpenVid index files under {index_dir}; expected entries.jsonl and video_embeddings.npy"
            )
        return cls(entries=load_entries_jsonl(entries_path), embeddings=np.load(embeddings_path))

    def search(
        self,
        *,
        prompt: str,
        embedder: LanguageBindTextVideoEmbedder,
        query_image_path: str | Path | None = None,
        query_text_weight: float = 0.5,
        query_image_weight: float = 0.5,
        top_k: int = 1,
        chunk_size: int = 65536,
    ) -> list[RetrievalResult]:
        query_parts: list[np.ndarray] = []
        weights: list[float] = []
        if prompt and query_text_weight > 0:
            query_parts.append(embedder.encode_text([prompt])[0])
            weights.append(float(query_text_weight))
        if query_image_path is not None and query_image_weight > 0:
            query_parts.append(embedder.encode_images([str(query_image_path)])[0])
            weights.append(float(query_image_weight))
        if not query_parts:
            raise ValueError("At least one positive query weight is required for retrieval.")

        query = np.zeros_like(query_parts[0], dtype="float32")
        total_weight = sum(weights)
        for weight, part in zip(weights, query_parts):
            query += (weight / total_weight) * part.astype("float32")
        query /= np.linalg.norm(query).clip(min=1e-12)

        best_indices: list[int] = []
        best_scores: list[float] = []
        for start in range(0, self.embeddings.shape[0], chunk_size):
            scores = self.embeddings[start : start + chunk_size] @ query
            local_k = min(top_k, scores.shape[0])
            local_indices = np.argpartition(-scores, kth=local_k - 1)[:local_k]
            best_indices.extend((start + local_indices).tolist())
            best_scores.extend(scores[local_indices].astype(float).tolist())

        order = np.argsort(-np.asarray(best_scores))[:top_k]
        results: list[RetrievalResult] = []
        for rank, pos in enumerate(order, start=1):
            entry_index = best_indices[int(pos)]
            results.append(
                RetrievalResult(
                    entry=self.entries[entry_index],
                    score=float(best_scores[int(pos)]),
                    rank=rank,
                )
            )
        return results
