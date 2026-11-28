"""Tests for evaluation metric functions."""

from eval.metrics import abstention_accuracy, citation_accuracy, mean_reciprocal_rank, recall_at_k


def test_retrieval_metrics() -> None:
    """Recall and reciprocal rank handle ranked retrieval."""

    assert recall_at_k({"a", "b"}, ["a", "c"], 2) == 0.5
    assert mean_reciprocal_rank({"b"}, ["a", "b"]) == 0.5


def test_abstention_and_citations() -> None:
    """Abstention and citation metrics are bounded and explicit."""

    assert abstention_accuracy(False, True) == 1.0
    assert abstention_accuracy(True, False) == 1.0
    assert citation_accuracy({"law-1"}, ["law-1"]) == 1.0
