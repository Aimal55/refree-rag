"""Fake-data tests for retrieval metadata filters and source priorities."""

import pytest
from qdrant_client.http.models import MatchAny, MatchValue

from referee_rag.generation.answer import format_context
from referee_rag.generation.prompts import (
    ANSWER_PROMPT,
    ANSWER_PROMPT_GEN_V2,
    answer_prompt_for,
)
from referee_rag.retrieval.filters import (
    apply_metadata_filters,
    chunk_from_payload,
    inject_supersedes_chunks,
)
from referee_rag.schemas import Chunk


def _chunk(
    chunk_id: str,
    *,
    source: str = "laws_book",
    priority: int = 1,
    score: float = 0.8,
    supersedes: list[str] | None = None,
) -> Chunk:
    return Chunk(
        id=chunk_id,
        source=source,
        law="12",
        clause="12.3",
        status="law",
        priority=priority,
        supersedes=supersedes or [],
        text="Fake rule text",
        score=score,
    )


def test_metadata_filter_builds_exact_and_any_conditions() -> None:
    query_filter = apply_metadata_filters(
        {"source": "laws_book", "law": ["12", "13"]}
    )
    assert query_filter is not None
    conditions = {condition.key: condition.match for condition in query_filter.must}
    assert isinstance(conditions["source"], MatchValue)
    assert conditions["source"].value == "laws_book"
    assert isinstance(conditions["law"], MatchAny)
    assert conditions["law"].any == ["12", "13"]


def test_metadata_filter_rejects_unknown_fields_and_empty_value_lists() -> None:
    with pytest.raises(ValueError, match="Unsupported metadata filter fields"):
        apply_metadata_filters({"text": "fake"})
    with pytest.raises(ValueError, match="cannot be empty"):
        apply_metadata_filters({"law": []})


def test_chunk_payload_conversion_normalizes_numeric_law_metadata() -> None:
    chunk = chunk_from_payload(
        {"id": "fake", "source": "circular_33", "law": 12, "text": "Fake text"}
    )
    assert chunk.law == "12"


def test_supersedes_injection_preserves_top_k_order_and_marks_added_chunks() -> None:
    top_k = [_chunk("book-1"), _chunk("book-2")]
    circular = _chunk(
        "circular-1",
        source="circular_33",
        priority=3,
        supersedes=["book-1"],
    )

    context = inject_supersedes_chunks(top_k, [circular])

    assert [chunk.id for chunk in context[:2]] == ["book-1", "book-2"]
    assert [chunk.id for chunk in context[2:]] == ["circular-1"]
    assert "supersedes_inject" in context[2].found_by
    assert [chunk.id for chunk in inject_supersedes_chunks([circular], top_k)[1:]] == [
        "book-1"
    ]


def test_supersedes_injection_caps_extras_at_three() -> None:
    top_k = [_chunk(f"book-{index}") for index in range(4)]
    candidates = [
        _chunk(
            f"circular-{index}",
            source="circular_33",
            priority=3,
            supersedes=[f"book-{index}"],
        )
        for index in range(4)
    ]

    context = inject_supersedes_chunks(top_k, candidates)

    assert [chunk.id for chunk in context[:4]] == [chunk.id for chunk in top_k]
    assert len(context) == 7
    assert all("supersedes_inject" in chunk.found_by for chunk in context[4:])


def test_context_labels_amendment_links_without_numeric_priority() -> None:
    circular = _chunk(
        "circular",
        source="circular_33",
        priority=3,
        supersedes=["book"],
    )
    book = _chunk("book", priority=1)

    context = format_context([circular, book])

    assert "[circular] circular_33, 12.3, law" in context
    assert "amends: book" in context
    assert "amended_by: circular" in context
    assert "priority" not in context
    assert "priority: 3" not in context


def test_gen_v2_adds_source_rules_without_changing_gen_v1() -> None:
    gen_v1 = " ".join(ANSWER_PROMPT.split())
    gen_v2 = " ".join(ANSWER_PROMPT_GEN_V2.split())
    assert answer_prompt_for("gen_v1") == ANSWER_PROMPT
    assert "Do not prefer one source" in gen_v1
    assert "Circulars are newer than the Laws book." in gen_v2
    assert "follow the circular and say so." in gen_v2
    assert "competition has adopted it." in gen_v2
    assert "Trials are experiments, not rules;" in gen_v2
    assert "Do not prefer one source" not in gen_v2
    with pytest.raises(ValueError, match="Unknown answer prompt version"):
        answer_prompt_for("gen_v3")
