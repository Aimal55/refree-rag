"""Reciprocal-rank fusion helpers for dense, sparse and rewritten queries."""

from __future__ import annotations

from collections.abc import Sequence

from ..schemas import Chunk


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Chunk]],
    *,
    k: int = 60,
    limit: int | None = None,
) -> list[Chunk]:
    """Fuse ranked lists with reciprocal rank fusion and stable tie ordering."""

    if k < 1:
        raise ValueError("RRF k must be at least one.")
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    methods: dict[str, list[str]] = {}
    first_seen: dict[str, int] = {}
    sequence = 0
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            if chunk.id not in first_seen:
                first_seen[chunk.id] = sequence
                sequence += 1
                chunks[chunk.id] = chunk
                methods[chunk.id] = []
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (k + rank)
            for method in chunk.found_by:
                if method not in methods[chunk.id]:
                    methods[chunk.id].append(method)

    ordered = sorted(
        scores,
        key=lambda chunk_id: (-scores[chunk_id], first_seen[chunk_id]),
    )
    if limit is not None:
        ordered = ordered[:limit]
    return [
        chunks[chunk_id].model_copy(
            update={
                "score": scores[chunk_id],
                "found_by": methods[chunk_id],
            }
        )
        for chunk_id in ordered
    ]


def hybrid_retrieve(
    dense_ranking: Sequence[Chunk],
    sparse_ranking: Sequence[Chunk],
    *,
    limit: int,
    k: int = 60,
) -> list[Chunk]:
    """Fuse one dense and one sparse result list."""

    return reciprocal_rank_fusion(
        [dense_ranking, sparse_ranking],
        k=k,
        limit=limit,
    )
