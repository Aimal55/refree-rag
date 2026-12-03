"""Metadata filtering and supersedes-context injection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from qdrant_client import QdrantClient
from qdrant_client.http.models import FieldCondition, Filter, MatchAny, MatchValue

from ..schemas import Chunk

MetadataValue = str | int | list[str | int]
_FILTERABLE_FIELDS = {"source", "law", "law_title", "clause", "status", "priority"}


def apply_metadata_filters(
    filters: Mapping[str, MetadataValue] | None,
) -> Filter | None:
    """Build an exact-match Qdrant filter from caller-supplied metadata."""

    if not filters:
        return None
    unknown_fields = set(filters) - _FILTERABLE_FIELDS
    if unknown_fields:
        raise ValueError(f"Unsupported metadata filter fields: {sorted(unknown_fields)}")

    conditions = []
    for field, value in filters.items():
        if isinstance(value, list):
            if not value:
                raise ValueError(f"Metadata filter values cannot be empty: {field}")
            match = MatchAny(any=value)
        else:
            match = MatchValue(value=value)
        conditions.append(FieldCondition(key=field, match=match))
    return Filter(must=conditions)


def inject_supersedes_chunks(
    top_k: Sequence[Chunk],
    linked_candidates: Sequence[Chunk],
    max_extra_chunks: int = 3,
) -> list[Chunk]:
    """Append linked chunks without changing dense order, capped at three extras."""

    if max_extra_chunks < 0:
        raise ValueError("max_extra_chunks cannot be negative.")

    top_ids = {chunk.id for chunk in top_k}
    candidates_by_id = {
        chunk.id: chunk for chunk in linked_candidates if chunk.id not in top_ids
    }
    injected: list[Chunk] = []
    injected_ids: set[str] = set()

    def append_candidate(chunk_id: str) -> None:
        if len(injected) >= max_extra_chunks or chunk_id in injected_ids:
            return
        candidate = candidates_by_id.get(chunk_id)
        if candidate is None:
            return
        injected_ids.add(chunk_id)
        injected.append(
            candidate.model_copy(
                update={
                    "found_by": list(
                        dict.fromkeys([*candidate.found_by, "supersedes_inject"])
                    )
                }
            )
        )

    for selected in top_k:
        for linked_id in selected.supersedes:
            append_candidate(linked_id)
        for candidate in linked_candidates:
            if selected.id in candidate.supersedes:
                append_candidate(candidate.id)

    return [*top_k, *injected]


def chunk_from_payload(
    payload: Mapping[str, object],
    score: float = 0.0,
    found_by: list[str] | None = None,
) -> Chunk:
    """Convert Qdrant payload metadata into the shared chunk schema."""

    return Chunk(
        id=str(payload.get("id", "")),
        source=str(payload.get("source", "")),
        law=str(payload.get("law") or ""),
        law_title=str(payload.get("law_title") or ""),
        clause=str(payload.get("clause") or ""),
        section_title=str(payload.get("section_title") or ""),
        status=str(payload.get("status") or ""),
        text=str(payload.get("text") or ""),
        context=str(payload.get("context") or ""),
        priority=int(payload.get("priority", 100)),
        supersedes=[str(item) for item in payload.get("supersedes", [])],
        token_count=int(payload.get("token_count", 0) or 0),
        score=score,
        found_by=list(found_by or []),
    )


def fetch_linked_candidates(
    client: QdrantClient,
    collection: str,
    top_k: Sequence[Chunk],
) -> list[Chunk]:
    """Fetch chunks directly referenced by, or linked back to, retrieved chunks."""

    top_ids = {chunk.id for chunk in top_k}
    referenced_ids = list(
        dict.fromkeys(
            linked_id
            for chunk in top_k
            for linked_id in chunk.supersedes
            if linked_id not in top_ids
        )
    )
    filters: list[Filter] = []
    if referenced_ids:
        filters.append(
            Filter(
                must=[
                    FieldCondition(key="id", match=MatchAny(any=referenced_ids))
                ]
            )
        )
    if top_ids:
        filters.append(
            Filter(
                must=[
                    FieldCondition(
                        key="supersedes",
                        match=MatchAny(any=sorted(top_ids)),
                    )
                ]
            )
        )

    candidates: dict[str, Chunk] = {}
    for scroll_filter in filters:
        offset = None
        while True:
            records, offset = client.scroll(
                collection_name=collection,
                scroll_filter=scroll_filter,
                limit=128,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for record in records:
                payload = dict(record.payload or {})
                chunk = chunk_from_payload(payload)
                candidates.setdefault(chunk.id, chunk)
            if offset is None:
                break
    return list(candidates.values())
