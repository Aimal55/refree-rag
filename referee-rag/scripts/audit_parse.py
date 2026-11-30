from __future__ import annotations

import re
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

LAW_STARTS = {
    1: 9, 2: 16, 3: 20, 4: 26, 5: 36, 6: 38, 7: 43, 8: 45,
    9: 55, 10: 59, 11: 109, 12: 115, 13: 131, 14: 135, 15: 141,
    16: 145, 17: 149,
}
LAW_ENDS = {
    1: 15, 2: 19, 3: 25, 4: 35, 5: 37, 6: 42, 7: 44, 8: 54,
    9: 58, 10: 108, 11: 114, 12: 130, 13: 134, 14: 140, 15: 144,
    16: 148, 17: 151,
}
LAW_TITLES = {
    1: "The Field of Play", 2: "The Ball", 3: "The Players",
    4: "The Players' Equipment", 5: "The Referee",
    6: "The Other Match Officials", 7: "The Duration of the Match",
    8: "The Start and Restart of Play", 9: "The Ball in and out of Play",
    10: "Determining the Outcome of a Match", 11: "Offside",
    12: "Fouls and Misconduct", 13: "Free Kicks", 14: "The Penalty Kick",
    15: "The Throw-in", 16: "The Goal Kick", 17: "The Corner Kick",
}


def split_spread_text(pdf: fitz.Document) -> list[tuple[int, int, str, str]]:
    sides: list[tuple[int, int, str, str]] = []
    side_index = 0
    for physical_page, page in enumerate(pdf, start=1):
        rect = page.rect
        left = fitz.Rect(rect.x0, rect.y0, rect.x0 + rect.width / 2, rect.y1)
        right = fitz.Rect(rect.x0 + rect.width / 2, rect.y0, rect.x1, rect.y1)
        for side_name, crop in (("left", left), ("right", right)):
            side_index += 1
            text = page.get_text("text", clip=crop)
            sides.append((side_index, physical_page, side_name, text))
    return sides


def printed_page(physical_page: int, side_name: str) -> int:
    return physical_page * 2 - 1 if side_name == "left" else physical_page * 2


def header_law(text: str) -> str:
    match = re.search(r"Laws of the Game\s+2026/27\s*\|\s*Law\s*(\d+)\s*\|", text, re.I)
    return match.group(1) if match else ""


def title_block_law(text: str) -> str:
    standalone = re.findall(r"(?m)^\s*Law\s*(\d+)\s*$", text, re.I)
    if standalone:
        return standalone[-1]
    for number, title in LAW_TITLES.items():
        if re.search(r"(?m)^\s*" + re.escape(title) + r"\s*$", text, re.I):
            return str(number)
    return ""


def contents_law(book_page: int) -> str:
    for number in range(1, 18):
        if LAW_STARTS[number] <= book_page <= LAW_ENDS[number]:
            return str(number)
    return ""


def word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]+(?:[-’'][A-Za-zÀ-ÖØ-öø-ÿ]+)*", text))


def is_full_sentence(text: str) -> bool:
    return any(re.search(r"[.!?]", line) and len(line.split()) >= 5 for line in text.splitlines())


def numbered_heading_candidates(text: str) -> list[tuple[str, str]]:
    return re.findall(r"(?m)^\s*(\d+)\.\s+(.{3,100})$", text)


def main() -> None:
    laws_pdf = RAW / "Laws of the Game 2026_27_double pages.pdf"
    with fitz.open(laws_pdf) as pdf:
        sides = split_spread_text(pdf)

    print("PAGE-TO-LAW TABLE — source disagreements or unresolved sides")
    print("side\tphysical_page\tbook_page\theader\tcontents\ttitle_block\tfinal")
    disagreement_count = 0
    graphics: list[tuple[int, str, int, str]] = []
    final_by_side: dict[int, str] = {}

    for side_index, physical_page, side_name, text in sides:
        book_page = printed_page(physical_page, side_name)
        header = header_law(text)
        contents = contents_law(book_page)
        title = title_block_law(text)
        sources = [value for value in (header, contents, title) if value]
        final = header or contents or title
        final_by_side[side_index] = final
        if len(set(sources)) > 1 or not final:
            disagreement_count += 1
            print("\t".join((str(side_index), f"{physical_page}:{side_name}", str(book_page), header or "-", contents or "-", title or "-", final or "-")))

        clean = re.sub(r"\s+", " ", text).strip()
        words = word_count(clean)
        headings = numbered_heading_candidates(text)
        if words < 25 and not headings and not is_full_sentence(clean):
            graphics.append((side_index, f"{physical_page}:{side_name}", words, clean[:60]))

    print(f"disagreement/unresolved sides: {disagreement_count}")

    print("\nGRAPHICS-LIKE SIDES — status=graphic candidates")
    print("side\tpage\tword_count\tfirst_60_characters")
    for side_index, page, words, preview in graphics:
        print(f"{side_index}\t{page}\t{words}\t{preview}")
    print(f"candidate count: {len(graphics)}")

    heading_counts = {str(number): 0 for number in range(1, 18)}
    other_counts = {
        "Notes and modifications": 0,
        "VAR protocol": 0,
        "Law changes": 0,
        "glossary": 0,
        "guidelines": 0,
    }
    list_flags: list[tuple[int, str, str]] = []

    for side_index, physical_page, side_name, text in sides:
        final = final_by_side.get(side_index, "")
        candidates = numbered_heading_candidates(text)
        for number, title in candidates:
            title_lower = title.lower()
            if re.search(r"(?i)^(principles|reviewable|practicalities|procedures|procedure|offences|additional|summary table)$", title_lower):
                list_flags.append((side_index, number, title))
            if final in heading_counts:
                heading_counts[final] += 1

        book_page = printed_page(physical_page, side_name)
        if book_page in range(9, 16):
            other_counts["Notes and modifications"] += len(candidates)
        elif 152 <= book_page <= 161:
            other_counts["VAR protocol"] += len(candidates)
        elif 162 <= book_page <= 165:
            other_counts["Law changes"] += len(candidates)
        elif 196 <= book_page <= 206:
            other_counts["glossary"] += len(candidates)
        elif 208 <= book_page <= 230:
            other_counts["guidelines"] += len(candidates)

    print("\nNUMBERED-HEADING COUNTS")
    print("part\tcount")
    for number in range(1, 18):
        print(f"Law {number}\t{heading_counts[str(number)]}")
    for name in ("Notes and modifications", "VAR protocol", "Law changes", "glossary", "guidelines"):
        print(f"{name}\t{other_counts[name]}")

    print("\nFLAGGED NUMBERED-LIST-LIKE CANDIDATES")
    print("side\tnumber\ttitle")
    for side_index, number, title in list_flags:
        print(f"{side_index}\t{number}\t{title[:100]}")

    md = (PROCESSED / "laws_book.md").read_text(encoding="utf-8")
    law11_start = md.find("## Law 11")
    print("\nACTUAL FIRST 40 LINES — Law 11")
    if law11_start >= 0:
        print("\n".join(md[law11_start:].splitlines()[:40]))

    circular33_text = (PROCESSED / "circular_33.md").read_text(encoding="utf-8")
    print("\nACTUAL FIRST 40 LINES — Circular 33")
    print("\n".join(circular33_text.splitlines()[:40]))


if __name__ == "__main__":
    main()
