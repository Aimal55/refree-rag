from referee_rag.ingestion.headings import detect_headings


def test_extracts_sequential_sections_and_subheading():
    records = [
        {
            "side": 45,
            "law": 99,
            "status": "law",
            "text": "## Law 99\n## Fake Law Title\n## 1. First section\n## Extra detail\n",
        },
        {
            "side": 46,
            "law": 99,
            "status": "law",
            "text": "## 2. Second section\n",
        },
    ]

    result = detect_headings(records, 99)

    assert [(item["number"], item["text"]) for item in result["headings"] if item["level"] == "section"] == [
        (1, "First section"),
        (2, "Second section"),
    ]
    assert [item["text"] for item in result["headings"] if item["level"] == "subheading"] == [
        "Extra detail"
    ]
    assert [item["text"] for item in result["title_block_lines"]] == [
        "Law 99",
        "Fake Law Title",
    ]


def test_rejects_out_of_sequence_numbered_heading():
    records = [
        {
            "side": 45,
            "law": 99,
            "status": "law",
            "text": "## 1. First section\n## 3. Skipped section\n## 2. Second section\n",
        }
    ]

    result = detect_headings(records, 99)

    assert [item["number"] for item in result["rejected"]] == [3]
    assert result["rejected"][0]["reason"] == "expected section number 2"
