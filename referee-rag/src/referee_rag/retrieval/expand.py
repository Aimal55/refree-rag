"""Resolve and append explicit Law/protocol cross-reference chunks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ..schemas import Chunk


def _section_number(chunk: Chunk) -> tuple[int, int, str]:
    parts = chunk.clause.split(".", maxsplit=1)
    if len(parts) != 2:
        return (10_000, 10_000, chunk.id)
    try:
        return (int(parts[0]), int(parts[1]), chunk.id)
    except ValueError:
        return (10_000, 10_000, chunk.id)


def resolve_cross_reference(
    edge: Mapping[str, str | None],
    indexed_chunks: Sequence[Chunk],
) -> Chunk | None:
    """Resolve one database edge to its indexed chunk."""

    kind = edge.get("target_kind")
    if kind == "clause":
        law = str(edge.get("target_law") or "")
        clause = str(edge.get("target_clause") or "")
        return next(
            (
                chunk for chunk in indexed_chunks
                if chunk.source == "laws_book"
                and chunk.law == law
                and chunk.clause == clause
            ),
            None,
        )
    if kind == "law":
        law = str(edge.get("target_law") or "")
        candidates = [
            chunk for chunk in indexed_chunks
            if chunk.source == "laws_book"
            and chunk.law == law
            and chunk.status == "law"
            and _section_number(chunk)[1] > 0
        ]
        return min(candidates, key=_section_number) if candidates else None
    if kind == "protocol":
        clause = str(edge.get("target_protocol") or "")
        return next(
            (
                chunk for chunk in indexed_chunks
                if chunk.source == "laws_book"
                and chunk.status in {"protocol", "var_protocol"}
                and chunk.clause == clause
            ),
            None,
        )
    return None


def expand_cross_references(
    ranked_chunks: Sequence[Chunk],
    context_chunks: Sequence[Chunk],
    edges: Sequence[Mapping[str, str | None]],
    indexed_chunks: Sequence[Chunk],
    *,
    max_per_source: int = 2,
    max_total: int = 3,
) -> tuple[list[Chunk], list[str]]:
    """Annotate top-ranked chunks and append at most three unique references."""

    if max_per_source < 0 or max_total < 0:
        raise ValueError("Cross-reference expansion caps cannot be negative.")
    edges_by_source: dict[str, list[Mapping[str, str | None]]] = {}
    for edge in edges:
        edges_by_source.setdefault(str(edge.get("source_chunk_id") or ""), []).append(edge)

    context = list(context_chunks)
    context_ids = {chunk.id for chunk in context}
    context_positions = {chunk.id: index for index, chunk in enumerate(context)}
    appended: list[Chunk] = []
    appended_ids: set[str] = set()
    for source in ranked_chunks[:3]:
        targets: list[Chunk] = []
        seen_for_source: set[str] = set()
        for edge in edges_by_source.get(source.id, []):
            target = resolve_cross_reference(edge, indexed_chunks)
            if target is None or target.id == source.id or target.id in seen_for_source:
                continue
            seen_for_source.add(target.id)
            targets.append(target)
            if len(targets) >= max_per_source:
                break

        reference_ids = [target.id for target in targets]
        position = context_positions.get(source.id)
        if position is not None:
            context[position] = context[position].model_copy(
                update={
                    "references": list(
                        dict.fromkeys([*context[position].references, *reference_ids])
                    )
                }
            )

        for target in targets:
            if len(appended) >= max_total:
                break
            if target.id in context_ids or target.id in appended_ids:
                continue
            appended_ids.add(target.id)
            appended.append(
                target.model_copy(
                    update={
                        "found_by": list(
                            dict.fromkeys([*target.found_by, "cross_ref"])
                        )
                    }
                )
            )
        if len(appended) >= max_total:
            break
    return [*context, *appended], [chunk.id for chunk in appended]
