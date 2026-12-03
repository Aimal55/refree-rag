"""Cross-encoder reranking for a bounded hybrid candidate pool."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..schemas import Chunk

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    """Lazy local sentence-transformers cross encoder."""

    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL, model: Any = None) -> None:
        self.model_name = model_name
        self._model = model

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        chunks: Sequence[Chunk],
        *,
        limit: int,
    ) -> list[Chunk]:
        if not chunks or limit <= 0:
            return []
        pairs = [(query, chunk.text) for chunk in chunks]
        scores = self._get_model().predict(pairs)
        score_values = scores.tolist() if hasattr(scores, "tolist") else list(scores)
        indexed = sorted(
            enumerate(zip(chunks, score_values, strict=True)),
            key=lambda item: (-float(item[1][1]), item[0]),
        )
        return [
            chunk.model_copy(
                update={
                    "score": float(score),
                    "found_by": list(dict.fromkeys([*chunk.found_by, "rerank"])),
                }
            )
            for _, (chunk, score) in indexed[:limit]
        ]


def rerank_chunks(
    query: str,
    chunks: Sequence[Chunk],
    *,
    limit: int,
    reranker: CrossEncoderReranker | None = None,
) -> list[Chunk]:
    """Rerank candidates, optionally using an injected test double."""

    return (reranker or CrossEncoderReranker()).rerank(query, chunks, limit=limit)
