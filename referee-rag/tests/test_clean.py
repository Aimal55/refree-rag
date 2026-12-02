import pytest

from referee_rag.ingestion.clean import (
    clean_common,
    clean_circular,
    has_table_like_rules,
    validate,
)


def test_fake_header_removed():
    text = "Laws of the Game 2026/27 | Law 1 | Fake title\nReal prose."
    assert "Laws of the Game 2026/27 |" not in clean_common(text)


def test_fake_list_split_keeps_bullets_separate():
    text = "- first item\n<!-- page:2 side:right -->\n- second item"
    cleaned = clean_common(text)
    assert "- first item" in cleaned
    assert "- second item" in cleaned


def test_fake_hyphenated_word_joined():
    text = "a fake hyphen-\nated word"
    assert "hyphenated" in clean_common(text)


def test_fake_table_like_rules_detected():
    text = "| 12.4 Offence | Sanction |"
    assert has_table_like_rules(text)


def test_fake_circular_footer_removed():
    text = (
        "Keep this sentence.\nJFAB\nZurich, 1 January 2026 SEC/2026/999"
        "\nCircular no. 999\nwww.theifab.com"
    )
    cleaned = clean_circular(text)
    assert "Keep this sentence." in cleaned
    assert "JFAB" not in cleaned
    assert "SEC/2026/999" not in cleaned
    assert "www.theifab.com" not in cleaned


def test_fake_logo_line_is_removed():
    assert clean_common("**IFAB**") == ""


def test_fake_letterhead_line_is_removed():
    assert clean_common("Circular no. 999") == ""


def test_fake_long_ifab_sentence_is_kept():
    text = "IFAB requires referees to apply fake rules consistently in matches"
    assert len(text.split()) == 10
    assert clean_common(text) == text


def test_fake_control_bullet_becomes_markdown_bullet_and_other_controls_are_removed():
    cleaned = clean_common("\x07Fake rule text\nOther\x01fake text")

    assert cleaned == "- Fake rule text\nOtherfake text"


def test_cleaned_record_validation_rejects_remaining_control_characters():
    with pytest.raises(ValueError, match="control characters"):
        validate([{"side": 1, "text": "Fake\x07 text", "law": None}])
