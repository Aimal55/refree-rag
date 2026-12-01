from referee_rag.ingestion.clean import clean_common, clean_circular, has_table_like_rules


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
    text = "| Offence | Sanction |\n| example | caution |"
    assert has_table_like_rules(text)


def test_fake_circular_footer_removed():
    text = "Keep this sentence.\nJFAB\nZurich, 1 January 2026 address JFAB\nwww.fake.example"
    cleaned = clean_circular(text)
    assert "Keep this sentence." in cleaned
    assert "JFAB" not in cleaned
    assert "www.fake.example" not in cleaned
