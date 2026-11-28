"""Retrieval and answer quality metrics for the evaluation harness."""

from typing import Iterable


def recall_at_k(relevant: set[str], retrieved: Iterable[str], k: int) -> float:
    """Compute recall for one question."""

    hits = set(list(retrieved)[:k]) & relevant
    return len(hits) / len(relevant) if relevant else 0.0


def mean_reciprocal_rank(relevant: set[str], retrieved: Iterable[str]) -> float:
    """Compute reciprocal rank for one retrieved ranked list."""

    for index, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / index
    return 0.0


def citation_accuracy(expected: set[str], actual: Iterable[str]) -> float:
    """Measure overlap between expected and generated citation identifiers."""

    actual_set = set(actual)
    if not expected:
        return 1.0 if not actual_set else 0.0
    return len(expected & actual_set) / len(expected)


def abstention_accuracy(expected_answerable: bool, abstained: bool) -> float:
    """Score whether abstention behavior matches answerability."""

    return 1.0 if (abstained != expected_answerable) else 0.0


def ruling_correctness(answer: str, expected: str, llm: object) -> float:
    """LLM-judge ruling correctness at temperature zero."""

    prompt = """Compare whether the candidate ruling conveys the same decision as the expected ruling.
Return only one JSON object: {\"score\": 0.0 or 1.0}.\nExpected: {expected}\nCandidate: {answer}""".format(expected=expected, answer=answer)
    response = llm.invoke([{"role": "user", "content": prompt}])
    return float(getattr(response, "score", 0.0))


def faithfulness(answer: str, context: str, llm: object) -> float:
    """LLM-judge whether the answer is supported by the provided context."""

    prompt = """Judge whether every factual claim in the answer is supported by the context.
Return only one JSON object: {\"score\": 0.0 or 1.0}.\nContext: {context}\nAnswer: {answer}""".format(context=context, answer=answer)
    response = llm.invoke([{"role": "user", "content": prompt}])
    return float(getattr(response, "score", 0.0))
