"""Retrieval, citation, abstention and aggregate evaluation metrics."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable


def retrieval_hit_at_k(expected_ids: set[str], retrieved_ids: Iterable[str], k: int) -> bool:
    """Return whether any expected chunk appears in the first k results."""

    return bool(expected_ids.intersection(list(retrieved_ids)[:k]))


def mean_reciprocal_rank(expected_ids: set[str], retrieved_ids: Iterable[str]) -> float:
    """Return reciprocal rank for the first expected chunk."""

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in expected_ids:
            return 1.0 / rank
    return 0.0


def citation_metrics(
    expected_chunk_groups: list[set[str]],
    cited_ids: list[str],
    retrieved_ids: set[str],
) -> dict[str, float | int]:
    """Score only cited chunks that were present in the retrieved context."""

    valid_cited = {chunk_id for chunk_id in cited_ids if chunk_id in retrieved_ids}
    expected_ids = set().union(*expected_chunk_groups) if expected_chunk_groups else set()
    covered = sum(bool(group & valid_cited) for group in expected_chunk_groups)
    invalid_count = sum(chunk_id not in retrieved_ids for chunk_id in cited_ids)
    return {
        "citation_hit": float(bool(expected_ids & valid_cited)),
        "citation_recall": covered / len(expected_chunk_groups) if expected_chunk_groups else 0.0,
        "invalid_citation_count": invalid_count,
        "invalid_citation_rate": invalid_count / len(cited_ids) if cited_ids else 0.0,
    }


def abstention_accuracy(answerable: bool, abstained: bool) -> float:
    """Score whether the answer's abstention matches answerability."""

    return float(abstained == (not answerable))


def aggregate_metrics(rows: list[dict]) -> dict:
    """Aggregate per-question metrics, with retrieval measures scoped to answerable items."""

    answerable = [row for row in rows if row["answerable"]]
    unanswerable = [row for row in rows if not row["answerable"]]
    verdicts = Counter(
        row["judge_verdict"]
        for row in answerable
        if row.get("judge_verdict") in {"correct", "partially_correct", "incorrect"}
    )

    def average(values: Iterable[float]) -> float | None:
        values = list(values)
        return sum(values) / len(values) if values else None

    return {
        "count": len(rows),
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "retrieval_hit_at_5": average(row["retrieval_hit_at_5"] for row in answerable),
        "mrr": average(row["mrr"] for row in answerable),
        "citation_hit": average(row["citation_hit"] for row in answerable),
        "citation_recall": average(row["citation_recall"] for row in answerable),
        "invalid_citation_rate": average(row["invalid_citation_rate"] for row in rows),
        "abstention_accuracy": average(row["abstention_accuracy"] for row in rows),
        "false_abstain_rate": average(float(row["abstained"]) for row in answerable),
        "miss_rate": average(float(not row["abstained"]) for row in unanswerable),
        "ruling_correct": {
            "correct": verdicts["correct"],
            "partially_correct": verdicts["partially_correct"],
            "incorrect": verdicts["incorrect"],
        },
        "mean_latency_ms": average(float(row["llm_latency_ms"]) for row in rows),
        "mean_wait_ms": average(float(row["wait_ms"]) for row in rows),
        "mean_cost_usd": average(float(row["cost_usd"]) for row in rows),
        "mean_would_cost_usd": average(float(row["would_cost_usd"]) for row in rows),
        "total_input_tokens": sum(int(row["input_tokens"]) for row in rows),
        "total_output_tokens": sum(int(row["output_tokens"]) for row in rows),
    }
