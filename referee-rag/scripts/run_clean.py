from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from referee_rag.ingestion.clean import (
    clean_circular_records,
    clean_law_records,
    recompute_heading_counts,
    split_book_sides,
    split_circular_pages,
    validate,
    word_count,
    write_jsonl,
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
CLEAN = PROCESSED / "clean"


def count_lines(text: str, limit: int = 40) -> str:
    lines = text.splitlines()
    return "\n".join(lines[:limit])


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean parsed IFAB markdown")
    parser.parse_args()

    laws_markdown = (PROCESSED / "laws_book.md").read_text(encoding="utf-8")
    records, raw_law_words = clean_law_records(laws_markdown, PROCESSED / "page_law_map.json")
    write_jsonl(CLEAN / "laws_book.jsonl", records)

    circular_outputs = []
    raw_circular_words = 0
    for number in (33, 34):
        markdown = (PROCESSED / f"circular_{number}.md").read_text(encoding="utf-8")
        circular_records, raw_words = clean_circular_records(markdown)
        write_jsonl(CLEAN / f"circular_{number}.jsonl", circular_records)
        raw_circular_words += raw_words
        circular_outputs.append((number, markdown, circular_records))

    print("FILES_WRITTEN")
    print(CLEAN / "laws_book.jsonl")
    for number in (33, 34):
        print(CLEAN / f"circular_{number}.jsonl")

    law12_sides = split_book_sides(laws_markdown)
    law12_raw = "\n".join(
        str(side["raw"])
        for side in law12_sides
        if int(side["side"]) in (115, 116)
    )
    law12_clean = "\n".join(
        str(record["text"])
        for record in records
        if record["side"] in (115, 116)
    )
    print("\nLAW12_LIST_CROSS_SIDE_BEFORE")
    print(count_lines(law12_raw))
    print("LAW12_LIST_CROSS_SIDE_AFTER")
    print(count_lines(law12_clean))

    circular_number, circular_markdown, circular_records = circular_outputs[0]
    print("\nCIRCULAR_PAGE_BEFORE")
    first_page = split_circular_pages(circular_markdown)[0]["raw"]
    print(count_lines(first_page))
    print("CIRCULAR_PAGE_AFTER")
    print(count_lines(circular_records[0]["text"]))

    validation = validate(records)
    print("\nVALIDATION")
    print(f"running_header_hits={validation['running_header_hits']}")
    print(f"marker_hits={validation['marker_hits']}")

    counts = recompute_heading_counts(records)
    print("heading_counts=" + ", ".join(f"L{law}:{counts.get(law, 0)}" for law in range(1, 18)))
    print("heading_differences=" + (str(validation["heading_differences"] or "none")))

    part_counts = Counter(str(record["part"]) for record in records)
    status_counts = Counter(str(record["status"]) for record in records)
    print("records_by_part=" + ", ".join(f"{part}:{part_counts[part]}" for part in sorted(part_counts)))
    print("records_by_status=" + ", ".join(f"{status}:{status_counts[status]}" for status in sorted(status_counts)))

    cleaned_law_words = sum(int(record["word_count"]) for record in records)
    cleaned_circular_words = sum(int(record["word_count"]) for output in circular_outputs for record in output[2])
    print(f"words_before_law={raw_law_words}")
    print(f"words_after_law={cleaned_law_words}")
    print(f"words_before_circulars={raw_circular_words}")
    print(f"words_after_circulars={cleaned_circular_words}")

    print("\nBLANK_GRAPHIC_SIDES")
    print("side\tword_count\tfirst_60_characters")
    blank_graphic_count = 0
    notes_in_list = []
    for record in records:
        if record["status"] in ("blank", "graphic"):
            blank_graphic_count += 1
            preview = str(record["text"]).replace("\n", " ")[:60]
            print(f"{record['side']}\t{record['word_count']}\t{preview}")
            if 17 <= int(record["side"]) <= 44:
                notes_in_list.append(record["side"])
    print(f"blank_graphic_count={blank_graphic_count}")
    print("notes_17_44_in_list=" + (str(notes_in_list) if notes_in_list else "none"))

    print("\nTABLE_RULE_SIDES")
    for side in (130, 144, 148):
        record = next(item for item in records if item["side"] == side)
        print(f"SIDE_{side}_STATUS={record['status']} WORD_COUNT={record['word_count']}")
        print(count_lines(str(record["text"]), 40))


if __name__ == "__main__":
    main()
