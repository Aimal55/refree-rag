"""Tests for evaluation metric functions."""

from eval.metrics import (
    abstention_accuracy,
    aggregate_metrics,
    citation_metrics,
    mean_reciprocal_rank,
    retrieval_hit_at_k,
)


def test_retrieval_hit_and_reciprocal_rank() -> None:
    """Hit@k and reciprocal rank handle ranked results."""

    assert retrieval_hit_at_k({"b"}, ["a", "b"], 2)
    assert not retrieval_hit_at_k({"b"}, ["a", "c"], 2)
    assert mean_reciprocal_rank({"b"}, ["a", "b"]) == 0.5


def test_citation_and_abstention_metrics() -> None:
    """Citation coverage counts expected groups and rejects uncited retrieved IDs."""

    assert abstention_accuracy(False, True) == 1.0
    assert abstention_accuracy(True, False) == 1.0
    assert citation_metrics(
        [{"law-1"}, {"law-2"}],
        ["law-1", "outside-context"],
        {"law-1", "law-2"},
    ) == {
        "citation_hit": 1.0,
        "citation_recall": 0.5,
        "invalid_citation_count": 1,
        "invalid_citation_rate": 0.5,
    }


def test_aggregate_metrics_scopes_retrieval_to_answerable_questions() -> None:
    """Retrieval scores omit unanswerable examples while abstention covers all."""

    metrics = aggregate_metrics(
        [
            {
                "answerable": True,
                "retrieval_hit_at_5": 1.0,
                "mrr": 0.5,
                "citation_hit": 1.0,
                "citation_recall": 1.0,
                "invalid_citation_rate": 0.0,
                "abstention_accuracy": 1.0,
                "abstained": False,
                "judge_verdict": "correct",
                "latency_ms": 100.0,
                "llm_latency_ms": 40.0,
                "wait_ms": 60.0,
                "cost_usd": 0.0,
                "would_cost_usd": 0.01,
                "input_tokens": 10,
                "output_tokens": 5,
            },
            {
                "answerable": False,
                "retrieval_hit_at_5": 0.0,
                "mrr": 0.0,
                "citation_hit": 0.0,
                "citation_recall": 0.0,
                "invalid_citation_rate": 0.0,
                "abstention_accuracy": 1.0,
                "abstained": True,
                "judge_verdict": None,
                "latency_ms": 200.0,
                "llm_latency_ms": 80.0,
                "wait_ms": 120.0,
                "cost_usd": 0.0,
                "would_cost_usd": 0.0,
                "input_tokens": 3,
                "output_tokens": 2,
            },
        ]
    )
    assert metrics["retrieval_hit_at_5"] == 1.0
    assert metrics["mrr"] == 0.5
    assert metrics["abstention_accuracy"] == 1.0
    assert metrics["mean_latency_ms"] == 60.0
    assert metrics["mean_wait_ms"] == 90.0
    assert metrics["ruling_correct"]["correct"] == 1
