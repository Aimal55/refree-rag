"""Tests for heading-based markdown chunking."""

from referee_rag.ingestion.chunk import chunk_markdown


def test_chunk_fake_markdown() -> None:
    """The baseline splitter identifies Law headings and text."""

    markdown = "# Law 1: The Field of Play\nText for one.\n\n## Law 2: The Ball\nText for two."
    chunks = chunk_markdown(markdown, source="fake")
    assert len(chunks) == 2
    assert chunks[0].law == "1"
    assert chunks[1].law_title == "The Ball"
