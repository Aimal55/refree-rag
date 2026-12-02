from __future__ import annotations

from referee_rag.ingestion import chunk_custom
from referee_rag.ingestion.chunk_custom import (
    Block,
    ChunkSettings,
    Draft,
    SourceLine,
    _merge_small,
    chunk_law,
)


def _record(text: str, side: int = 45) -> dict[str, object]:
    return {
        "side": side,
        "page": side // 2,
        "part": "law",
        "law": 1,
        "law_title": "Practice Law",
        "status": "law",
        "text": text,
        "word_count": len(text.split()),
    }


def test_chunks_three_sequential_sections(monkeypatch) -> None:
    monkeypatch.setitem(chunk_custom.EXPECTED_HEADING_COUNTS, 1, 3)
    record = _record(
        "## Law\n## Practice Law\n"
        "## 1. First section\nAlpha text.\n"
        "## 2. Second section\nBeta text.\n"
        "## 3. Third section\nGamma text."
    )

    chunks = chunk_law([record], 1, ChunkSettings(min_tokens=1))

    assert [chunk["clause"] for chunk in chunks] == ["1.1", "1.2", "1.3"]
    assert all(chunk["law_title"] == "Practice Law" for chunk in chunks)


def test_long_subheading_parts_repeat_headings_and_keep_bullets(monkeypatch) -> None:
    monkeypatch.setitem(chunk_custom.EXPECTED_HEADING_COUNTS, 1, 3)
    record = _record(
        "## Law\n## Practice Law\n"
        "## 1. First section\n"
        "## Detail group\n"
        "First paragraph has several words for a useful chunk boundary.\n\n"
        "- one indivisible bullet with several words that stays together\n\n"
        "- another indivisible bullet with several words that stays together\n"
        "## 2. Second section\nShort text.\n"
        "## 3. Third section\nShort text."
    )
    settings = ChunkSettings(max_tokens=18, hard_max_tokens=50, min_tokens=1)
    chunks = chunk_law([record], 1, settings)
    first_section = [chunk for chunk in chunks if chunk["section"] == 1]

    assert len(first_section) >= 2
    assert all("## 1. First section" in chunk["text"] for chunk in first_section)
    assert all("## Detail group" in chunk["text"] for chunk in first_section)
    for chunk in first_section:
        if "- one indivisible bullet" in chunk["text"]:
            assert "stays together" in chunk["text"]
        if "- another indivisible bullet" in chunk["text"]:
            assert "stays together" in chunk["text"]


def test_tiny_fragment_merges_into_neighboring_same_section() -> None:
    previous = Draft(
        1,
        "First section",
        ["Law 1 (Practice Law)", "1. First section"],
        [SourceLine("A longer opening sentence with enough words.", 45, 22, 0)],
    )
    tiny = Draft(
        1,
        "First section",
        ["Law 1 (Practice Law)", "1. First section", "Detail"],
        [SourceLine("tiny", 45, 22, 1)],
    )

    merged = _merge_small([previous, tiny], ChunkSettings(min_tokens=8))

    assert len(merged) == 1
    assert "tiny" in merged[0].text


def test_large_bullet_group_is_not_split_internally() -> None:
    block = Block(
        [
            SourceLine(
                "- one bullet with enough words to exceed the soft limit but not the hard limit",
                45,
                22,
                3,
            )
        ]
    )
    settings = ChunkSettings(max_tokens=5, hard_max_tokens=30, min_tokens=1)

    chunks = chunk_custom._split_unit(
        1,
        "Practice Law",
        1,
        "First section",
        None,
        None,
        [block],
        settings,
        SourceLine("## 1. First section", 45, 22, 0),
    )

    assert len(chunks) == 1
    assert chunks[0].text.endswith("words to exceed the soft limit but not the hard limit")


def test_asterisk_footnote_stays_with_its_preceding_block() -> None:
    lines = [
        SourceLine("## 1. First section", 45, 22, 0),
        SourceLine("- a rule with a related footnote", 45, 22, 1),
        SourceLine("", 45, 22, 2),
        SourceLine("\x07* a short footnote", 45, 22, 3),
    ]
    events = {
        (45, 0): {"level": "section", "text": "First section", "number": 1},
    }

    _, _, units = chunk_custom._units_for_section(lines, events, 1)

    assert len(units) == 1
    assert len(units[0][2]) == 1
    assert "short footnote" in units[0][2][0].text
