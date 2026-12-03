"""Live dev-only rewrite and retrieval comparison using the disk model cache."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from langchain_core.messages import HumanMessage

from referee_rag.config import load_config
from referee_rag.generation.decompose import (
    RewriteQueries,
    parse_rewrite_result,
    rewrite_prompt,
)
from referee_rag.generation.llm import make_llm
from referee_rag.generation.prompts import REWRITE_PROMPT_VERSION
from referee_rag.generation.runtime import (
    CachedChatModel,
    DailyQuotaExhaustedError,
    TransientModelRetriesExhausted,
)
from referee_rag.retrieval.hybrid import reciprocal_rank_fusion
from referee_rag.schemas import GoldenItem

from .id_map import CHUNKS_PATH, GOLDEN_PATH, read_jsonl, resolve_citations

ROOT = Path(__file__).resolve().parents[1]
PRINT_QUERY_IDS = {"m02", "b08", "e17", "m01", "b01", "b03", "m12", "b19"}


def _dev_items() -> list[GoldenItem]:
    return [
        GoldenItem.model_validate(row)
        for row in read_jsonl(GOLDEN_PATH)
        if row.get("split") == "dev"
    ]


def _expected_groups(items: list[GoldenItem]) -> dict[str, set[str]]:
    chunks = read_jsonl(CHUNKS_PATH)
    result: dict[str, set[str]] = {}
    for item in items:
        resolved, unresolved = resolve_citations([item.model_dump()], chunks)
        if unresolved:
            raise ValueError(f"Unresolved dev citation(s) for {item.id}.")
        result[item.id] = {
            chunk_id
            for citation in resolved
            for chunk_id in citation["chunk_ids"]
        }
    return result


def _retrieve(retriever: object, queries: list[str], top_k: int):
    rankings = [
        retriever.retrieve_ranked(query, top_k, filters=None)
        for query in queries
    ]
    return (
        rankings[0]
        if len(rankings) == 1
        else reciprocal_rank_fusion(rankings, k=60, limit=top_k)
    )


def _expected_rank(expected_ids: set[str], chunks: list) -> int | None:
    ranks = [
        rank
        for rank, chunk in enumerate(chunks, start=1)
        if chunk.id in expected_ids
    ]
    return min(ranks) if ranks else None


def _score(items, expected, rankings):
    grouped = defaultdict(list)
    for item in items:
        if not item.answerable:
            continue
        rank = _expected_rank(expected[item.id], rankings[item.id])
        grouped[item.difficulty].append(rank)
    result = {}
    for difficulty in ("easy", "medium", "brutal"):
        ranks = grouped[difficulty]
        result[difficulty] = {
            "count": len(ranks),
            "hit_at_5": sum(rank is not None and rank <= 5 for rank in ranks) / len(ranks),
            "mrr": sum(1 / rank if rank is not None else 0.0 for rank in ranks) / len(ranks),
        }
    all_ranks = [rank for values in grouped.values() for rank in values]
    result["overall"] = {
        "count": len(all_ranks),
        "hit_at_5": sum(rank is not None and rank <= 5 for rank in all_ranks)
        / len(all_ranks),
        "mrr": sum(1 / rank if rank is not None else 0.0 for rank in all_ranks)
        / len(all_ranks),
    }
    return result


def main() -> int:
    config = load_config("rerank_v1")
    items = _dev_items()
    if len(items) != 48:
        raise ValueError(f"Expected 48 dev questions, found {len(items)}.")
    expected = _expected_groups(items)
    from referee_rag.pipeline import _default_retriever

    retriever = _default_retriever(config)
    model = make_llm(
        config.generator_model,
        temperature=config.temperature,
        thinking_level=config.thinking_level,
        max_output_tokens=config.max_output_tokens,
    )
    rewrite_llm = CachedChatModel(
        model,
        model_name=config.generator_model,
        prompt_version=REWRITE_PROMPT_VERSION,
        temperature=config.temperature,
        cache_dir=ROOT / config.llm_cache_path,
        requests_per_minute=config.requests_per_minute["generator"],
        retries=config.rate_limit_retries,
    )
    structured = rewrite_llm.with_structured_output(
        RewriteQueries, method="json_schema", include_raw=True
    )
    rewritten: dict[str, list[str]] = {}
    cache_hits = 0
    api_calls = 0
    input_tokens = 0
    output_tokens = 0
    llm_latency_ms = 0.0
    try:
        for position, item in enumerate(items, start=1):
            try:
                result = structured.invoke(
                    [HumanMessage(content=rewrite_prompt(item.question))]
                )
            except DailyQuotaExhaustedError as error:
                print(f"DAILY_QUOTA_STOPPED call_id={item.id}: {error}")
                print(f"rewrite_completed={len(rewritten)}/48")
                return 3
            except TransientModelRetriesExhausted as error:
                print(f"TRANSIENT_MODEL_FAILURE call_id={item.id}: {error}")
                print(f"rewrite_completed={len(rewritten)}/48")
                return 4
            queries, parse_error = parse_rewrite_result(result, item.question)
            rewritten[item.id] = queries
            cache_hits += int(bool(result.get("_cache_hit")))
            api_calls += int(result.get("_api_calls", 0))
            raw = result.get("raw")
            usage = getattr(raw, "usage_metadata", None)
            if isinstance(usage, dict):
                input_tokens += int(usage.get("input_tokens", 0))
                output_tokens += int(usage.get("output_tokens", 0))
            llm_latency_ms += float(result.get("_llm_latency_ms", 0.0))
            if item.id in PRINT_QUERY_IDS:
                print(f"REWRITE id={item.id} queries={json.dumps(queries, ensure_ascii=False)}")
                if parse_error:
                    print(f"REWRITE_PARSE_ERROR id={item.id} error={parse_error}")
            print(f"rewrite_progress={position}/48 id={item.id}")

        original_rankings = {
            item.id: _retrieve(retriever, [item.question], config.top_k)
            for item in items
        }
        rewritten_rankings = {
            item.id: _retrieve(retriever, rewritten[item.id], config.top_k)
            for item in items
        }
        original_metrics = _score(items, expected, original_rankings)
        rewritten_metrics = _score(items, expected, rewritten_rankings)
        print(
            f"REWRITE_CALLS logical=48 new_api_calls={api_calls} "
            f"cache_hits={cache_hits} input_tokens={input_tokens} "
            f"output_tokens={output_tokens} llm_latency_ms={llm_latency_ms:.1f}"
        )
        print("RETRIEVAL_METRICS split=dev answerable_only")
        for group in ("overall", "easy", "medium", "brutal"):
            before = original_metrics[group]
            after = rewritten_metrics[group]
            print(
                f"{group} n={before['count']} "
                f"without_rewrite_hit@5={before['hit_at_5']:.4f} "
                f"without_rewrite_mrr={before['mrr']:.4f} "
                f"with_rewrite_hit@5={after['hit_at_5']:.4f} "
                f"with_rewrite_mrr={after['mrr']:.4f}"
            )
        changed = []
        for item in items:
            if not item.answerable:
                continue
            old_rank = _expected_rank(expected[item.id], original_rankings[item.id])
            new_rank = _expected_rank(expected[item.id], rewritten_rankings[item.id])
            if old_rank != new_rank:
                changed.append((item.id, old_rank, new_rank))
        print(f"EXPECTED_RANK_CHANGES count={len(changed)}")
        for item_id, old_rank, new_rank in changed:
            print(
                f"id={item_id} old_rank={old_rank or 'not_retrieved'} "
                f"new_rank={new_rank or 'not_retrieved'}"
            )
        for item_id in ("m02", "b08", "m01", "e17"):
            old_rank = _expected_rank(expected[item_id], original_rankings[item_id])
            new_rank = _expected_rank(expected[item_id], rewritten_rankings[item_id])
            print(
                f"FOCUS_RANK id={item_id} expected_rank_without_rewrite="
                f"{old_rank or 'not_retrieved'} expected_rank_with_rewrite="
                f"{new_rank or 'not_retrieved'}"
            )
    finally:
        retriever.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
