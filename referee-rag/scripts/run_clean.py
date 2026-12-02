from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from referee_rag.ingestion.clean import (
    clean_circular_with_audit,
    clean_common_with_audit,
    clean_circular_records,
    clean_law_records,
    part_and_status,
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


def print_word_removal_table(
    laws_markdown: str,
    laws_records: list[dict[str, object]],
    circular_outputs: list[tuple[int, str, list[dict[str, object]]]],
) -> list[str]:
    totals: dict[str, Counter[str]] = defaultdict(Counter)
    law_records_by_side = {int(record["side"]): record for record in laws_records}

    for raw_side in split_book_sides(laws_markdown):
        side = int(raw_side["side"])
        part, _ = part_and_status(side)
        raw_text = str(raw_side["raw"])
        _, removed = clean_common_with_audit(raw_text)
        if 241 <= side <= 262:
            for line in raw_text.splitlines():
                if line.strip() in ("Notes", "## Notes"):
                    removed["headers"] += word_count(line)
        cleaned_record = law_records_by_side[side]
        totals[part]["raw"] += word_count(raw_text)
        totals[part]["cleaned"] += int(cleaned_record["word_count"])
        totals[part]["known_removed"] += sum(removed.values())

    for number, markdown, records in circular_outputs:
        pages = split_circular_pages(markdown)
        for index, raw_page in enumerate(pages):
            raw_text = str(raw_page["raw"])
            _, removed = clean_circular_with_audit(raw_text)
            part = f"circular_{number}"
            totals[part]["raw"] += word_count(raw_text)
            totals[part]["cleaned"] += int(records[index]["word_count"])
            totals[part]["known_removed"] += sum(removed.values())

    print("\nWORD_REMOVAL_BY_PART")
    print("part\traw_words\tcleaned_words\twords_removed\tknown_removed\tunexplained_pct")
    errors = []
    for part in sorted(totals):
        row = totals[part]
        removed = row["raw"] - row["cleaned"]
        unexplained = max(0, removed - row["known_removed"])
        percentage = (100 * unexplained / row["raw"]) if row["raw"] else 0.0
        print(
            f"{part}\t{row['raw']}\t{row['cleaned']}\t{removed}"
            f"\t{row['known_removed']}\t{percentage:.3f}%"
        )
        if percentage > 2:
            errors.append(f"{part}: unexplained word removal {percentage:.3f}% exceeds 2%")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean parsed IFAB markdown")
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Print validation and counts without excerpts from document text.",
    )
    args = parser.parse_args()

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

    if not args.summary_only:
        side80 = next(record for record in records if record["side"] == 80)
        print(f"\nSIDE_80_FIRST_15_LINES word_count={side80['word_count']}")
        print(count_lines(str(side80["text"]), 15))

        side116 = next(record for record in records if record["side"] == 116)
        side117 = next(record for record in records if record["side"] == 117)
        print("\nLAW12_SIDE_116_LAST_8_LINES")
        print("\n".join(str(side116["text"]).splitlines()[-8:]))
        print("LAW12_SIDE_117_FIRST_8_LINES")
        print("\n".join(str(side117["text"]).splitlines()[:8]))

        _circular_number, _circular_markdown, circular_records = circular_outputs[0]
        print("\nCIRCULAR_33_PAGE_1_FIRST_25_LINES")
        print(count_lines(str(circular_records[0]["text"]), 25))

    validation = validate(records)
    print("\nVALIDATION")
    print(f"running_header_hits={validation['running_header_hits']}")
    print(f"marker_hits={validation['marker_hits']}")
    print(f"control_character_hits={validation['control_character_hits']}")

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
    word_loss_errors = print_word_removal_table(laws_markdown, records, circular_outputs)

    print("\nBLANK_GRAPHIC_SIDES")
    if not args.summary_only:
        print("side\tword_count\tfirst_60_characters")
    blank_graphic_count = 0
    notes_in_list = []
    for record in records:
        if record["status"] in ("blank", "graphic"):
            blank_graphic_count += 1
            if not args.summary_only:
                preview = str(record["text"]).replace("\n", " ")[:60]
                print(f"{record['side']}\t{record['word_count']}\t{preview}")
            if 17 <= int(record["side"]) <= 44:
                notes_in_list.append(record["side"])
    print(f"blank_graphic_count={blank_graphic_count}")
    print("notes_17_44_in_list=" + (str(notes_in_list) if notes_in_list else "none"))

    if word_loss_errors:
        print("\nWORD_LOSS_VALIDATION=FAIL")
        for error in word_loss_errors:
            print(f"- {error}")
        return 1
    print("\nWORD_LOSS_VALIDATION=PASS")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
