"""Offline dev-only cross-reference context comparison."""

from __future__ import annotations

from pathlib import Path

from referee_rag.config import load_config
from referee_rag.ingestion.crossrefs import read_crossrefs
from referee_rag.retrieval.expand import expand_cross_references

from .id_map import CHUNKS_PATH, read_jsonl, resolve_citations
from .rewrite_retrieval_check import _dev_items

ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = ROOT / "data" / "processed" / "crossrefs.db"


def main() -> int:
    config = load_config("rerank_v1")
    items = _dev_items()
    chunks = read_jsonl(CHUNKS_PATH)
    expected: dict[str, set[str]] = {}
    for item in items:
        resolved, unresolved = resolve_citations([item.model_dump()], chunks)
        if unresolved:
            raise ValueError(f"Unresolved dev citation(s) for {item.id}.")
        expected[item.id] = {
            chunk_id
            for citation in resolved
            for chunk_id in citation["chunk_ids"]
        }

    from referee_rag.pipeline import _default_retriever

    retriever = _default_retriever(config)
    edges = read_crossrefs(DATABASE_PATH)
    indexed_chunks = retriever.all_indexed_chunks()
    before_hits = 0
    after_hits = 0
    extra_tokens = 0
    changed: list[tuple[str, bool, bool, list[str]]] = []
    try:
        for item in items:
            ranked = retriever.retrieve_ranked(item.question, config.top_k)
            before_context = retriever.expand_supersedes(ranked)
            after_context, added_ids = expand_cross_references(
                ranked,
                before_context,
                edges,
                indexed_chunks,
            )
            before_hit = item.answerable and bool(
                expected[item.id] & {chunk.id for chunk in before_context}
            )
            after_hit = item.answerable and bool(
                expected[item.id] & {chunk.id for chunk in after_context}
            )
            before_hits += int(before_hit)
            after_hits += int(after_hit)
            by_id = {chunk.id: chunk for chunk in indexed_chunks}
            extra_tokens += sum(
                by_id[chunk_id].token_count for chunk_id in added_ids
            )
            if before_hit != after_hit:
                changed.append((item.id, before_hit, after_hit, added_ids))
    finally:
        retriever.close()

    answerable_count = sum(item.answerable for item in items)
    print(
        f"CROSSREF_DEV answerable={answerable_count} "
        f"without_expansion_final_context_hit={before_hits / answerable_count:.4f} "
        f"with_expansion_final_context_hit={after_hits / answerable_count:.4f}"
    )
    print(
        f"mean_extra_tokens_per_dev_question={extra_tokens / len(items):.2f} "
        f"denominator={len(items)}"
    )
    print(f"FINAL_CONTEXT_HIT_CHANGED count={len(changed)}")
    for item_id, before, after, ids in changed:
        print(
            f"id={item_id} before={int(before)} after={int(after)} "
            f"cross_ref_ids={ids}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
