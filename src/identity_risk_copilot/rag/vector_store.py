from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from identity_risk_copilot.io_utils import ensure_directory
from identity_risk_copilot.schemas import DocumentChunk

try:  # pragma: no cover
    import faiss
except ImportError:  # pragma: no cover
    faiss = None


class VectorStore:
    def __init__(self, embeddings: np.ndarray, chunks: list[DocumentChunk]) -> None:
        self.embeddings = embeddings.astype("float32")
        self.chunks = chunks
        self._index = self._build_index(self.embeddings)

    @classmethod
    def from_vectors(
        cls,
        vectors: list[list[float]],
        chunks: list[DocumentChunk],
    ) -> "VectorStore":
        matrix = np.array(vectors, dtype="float32")
        matrix = cls._normalize(matrix)
        return cls(matrix, chunks)

    @staticmethod
    def _normalize(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    def _build_index(self, matrix: np.ndarray) -> Any:
        if faiss is not None:
            index = faiss.IndexFlatIP(matrix.shape[1])
            index.add(matrix)
            return index
        return None

    def search(self, query_vector: list[float], top_k: int) -> list[DocumentChunk]:
        return [chunk for chunk, _score in self.search_with_scores(query_vector, top_k)]

    def search_with_scores(self, query_vector: list[float], top_k: int) -> list[tuple[DocumentChunk, float]]:
        query = np.array([query_vector], dtype="float32")
        query = self._normalize(query)
        if self._index is not None:
            scores, indices = self._index.search(query, top_k)
            ordered = [
                (self.chunks[idx], float(scores[0][pos]))
                for pos, idx in enumerate(indices[0])
                if idx >= 0
            ]
            return ordered

        scores = np.dot(self.embeddings, query[0])
        indices = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[int(index)], float(scores[int(index)])) for index in indices]

    def persist(self, path_prefix: Path) -> None:
        ensure_directory(path_prefix.parent)
        np.save(path_prefix.with_suffix(".npy"), self.embeddings)
        payload = [chunk.model_dump(mode="json") for chunk in self.chunks]
        path_prefix.with_suffix(".json").write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )
        if self._index is not None and faiss is not None:
            faiss.write_index(self._index, str(path_prefix.with_suffix(".faiss")))

    @classmethod
    def load(cls, path_prefix: Path) -> "VectorStore | None":
        npy_path = path_prefix.with_suffix(".npy")
        json_path = path_prefix.with_suffix(".json")
        if not npy_path.exists() or not json_path.exists():
            return None

        embeddings = np.load(npy_path)
        chunks = [DocumentChunk.model_validate(item) for item in json.loads(json_path.read_text())]
        store = cls(embeddings, chunks)
        faiss_path = path_prefix.with_suffix(".faiss")
        if faiss is not None and faiss_path.exists():
            store._index = faiss.read_index(str(faiss_path))
        return store
