from __future__ import annotations

from referee_rag.ingestion.chunk_custom import ChunkSettings
from referee_rag.ingestion.chunk_task4 import (
    chunk_circular33,
    chunk_circular34,
    chunk_notes,
    normalize_heading_for_match,
)
from referee_rag.ingestion.enrich import enrich_chunks
from eval.id_map import resolve_citations


def test_heading_match_normalizes_unicode_quotes():
    assert normalize_heading_for_match("Fake\u2019s \u201ctrial\u201d") == 'fake\'s "trial"'


def _book_record(side: int, text: str, status: str = "protocol") -> dict[str, object]:
    return {
        "side": side,
        "page": (side + 1) // 2,
        "part": "notes",
        "law": None,
        "law_title": None,
        "status": status,
        "text": text,
        "word_count": max(4, len(text.split())),
    }


def test_notes_protocols_keep_cross_reference_lines_in_protocol() -> None:
    records = [
        _book_record(
            22,
            "## General modifications\nGeneral guidance text with enough words to retain.\n"
            "## Time-limited substitution protocol\n"
            "## Introduction\nOpening guidance has a few words for this example.\n"
            "## Law 5. Example official\nA cross-reference remains in this protocol.",
        )
    ]

    chunks = chunk_notes(records, ChunkSettings())

    protocol = next(
        chunk for chunk in chunks
        if chunk["clause"] == "notes:time_limited_substitution_protocol"
    )
    assert protocol["clause"] == "notes:time_limited_substitution_protocol"
    assert protocol["heading_path"][0] == "Time-limited substitution protocol"
    assert "Law 5. Example official" in protocol["text"]
    assert any(chunk["clause"] == "notes:general_modifications" for chunk in chunks)


def test_circular33_splits_items_and_reads_law_metadata() -> None:
    records = [
        {
            "page": 1,
            "text": (
                "Introductory material.\n"
                "## 1. A sufficiently long first item title\n"
                "Intro paragraph for the first item.\n"
                "## Law 12 - Example law title\n"
                "## 4. Example section title\nAmendment wording is kept.\n"
                "## 2. A sufficiently long second item title\n"
                "The second item has a short introductory paragraph.\n"
                "## Law 3 - Another example title\n"
                "## 1. Another example section\nSecond item text is kept."
                "\n## Law 7 - A third example title\n"
                "## 5. A different section title\nMore example text is kept.\n"
                "## Law 12 - A fourth example title\n"
                "## 4. A final section title\nFirst part of the final law block.\n"
                "## Law 12 - A fourth example title\n"
                "## 4. A final section title\nSecond part of the final law block."
            ),
            "word_count": 40,
        }
    ]

    chunks = chunk_circular33(records, ChunkSettings())

    first = next(chunk for chunk in chunks if chunk["clause"] == "item_1")
    second_chunks = [chunk for chunk in chunks if chunk["clause"] == "item_2"]
    assert first["law"] == 12 and first["section"] == 4
    assert [chunk["law"] for chunk in second_chunks] == [3, 7, 12]
    assert [chunk["part_index"] for chunk in second_chunks] == [1, 2, 3]
    assert all(chunk["n_parts"] == 3 for chunk in second_chunks)
    assert "introductory paragraph" in second_chunks[0]["text"]
    assert "Second part of the final law block" in second_chunks[2]["text"]
    assert "Intro paragraph" in first["text"]


def test_circular34_clauses_and_enrichment_targets() -> None:
    records = [
        {
            "page": 1,
            "text": (
                "## I. Clarifications\n"
                "## 1. First example clarification\nSome detail follows.\n"
                "## II. Trials\n"
                "## 1. First example trial\nTrial detail follows."
            ),
            "word_count": 20,
        }
    ]
    config = {
        "circular_34": {
            "clarification_1": [{"law": "3", "section": "3"}],
        }
    }
    book = [
        {
            "id": "laws_book:3.3:p1",
            "source": "laws_book",
            "status": "law",
            "law": 3,
            "section": 3,
            "clause": "3.3",
        }
    ]

    circular_chunks = chunk_circular34(records, ChunkSettings(), config)
    enriched = enrich_chunks([*book, *circular_chunks], config, ["law", "clarification", "trial"])
    clarification = next(chunk for chunk in enriched if chunk["clause"] == "clarification_1")
    trial = next(chunk for chunk in enriched if chunk["clause"] == "trial_1")

    assert clarification["law"] == 3
    assert clarification["supersedes"] == ["laws_book:3.3:p1"]
    assert trial["supersedes"] == []
    assert clarification["priority"] == 3
    assert clarification["index_by_default"] is True


def test_golden_resolver_matches_source_and_clause_across_parts() -> None:
    golden = [
        {
            "id": "fake-question",
            "expected_citations": [
                {"source": "laws_book", "law": "3", "clause": "3.3"}
            ],
        }
    ]
    chunks = [
        {"id": "laws_book:3.3:p2", "source": "laws_book", "clause": "3.3"}
    ]

    resolved, unresolved = resolve_citations(golden, chunks)

    assert len(resolved) == 1
    assert not unresolved
