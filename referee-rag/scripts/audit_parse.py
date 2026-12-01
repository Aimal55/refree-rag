from __future__ import annotations

import json
import re
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

LAW_TITLES = {
    1: "The Field of Play", 2: "The Ball", 3: "The Players",
    4: "The Players' Equipment", 5: "The Referee",
    6: "The Other Match Officials", 7: "The Duration of the Match",
    8: "The Start and Restart of Play", 9: "The Ball In and Out of Play",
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
    for number, title in LAW_TITLES.items():
        if re.search(r"(?m)^\s*" + re.escape(title) + r"\s*$", text, re.I):
            return str(number)
    return ""


def standalone_law_numbers(text: str) -> list[str]:
    return re.findall(r"(?m)^\s*Law\s*(\d+)\s*$", text, re.I)


def word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]+(?:[-’'][A-Za-zÀ-ÖØ-öø-ÿ]+)*", text))


def is_full_sentence(text: str) -> bool:
    return any(re.search(r"[.!?]", line) and len(line.split()) >= 5 for line in text.splitlines())


def numbered_heading_candidates(text: str) -> list[tuple[str, str]]:
    return re.findall(r"(?m)^\s*(\d+)\.\s+([^\r\n]{3,100})$", text)


def short_heading(title: str) -> bool:
    clean = re.sub(r"\s+", " ", title).strip()
    return len(clean.split()) <= 12 and not re.search(r"[.!?;:]", clean)


def find_law_boundaries(sides: list[tuple[int, int, str, str]]) -> dict[int, int]:
    title_sides: dict[int, list[int]] = {number: [] for number in range(1, 18)}
    standalone_sides: dict[int, list[int]] = {number: [] for number in range(1, 18)}
    for side_index, _physical, _name, text in sides:
        title = title_block_law(text)
        if title:
            title_sides[int(title)].append(side_index)
        for number in standalone_law_numbers(text):
            if number.isdigit() and 1 <= int(number) <= 17:
                standalone_sides[int(number)].append(side_index)

    boundaries: dict[int, int] = {}
    previous = 0
    for number in range(1, 18):
        choices: list[int] = []
        choices.extend(standalone_sides[number])
        if not choices:
            for title_side in title_sides[number]:
                nearby_headers = [side for side in range(max(1, title_side - 1), min(len(sides) + 1, title_side + 2))]
                choices.extend(nearby_headers)
        choices = sorted(set(choices))
        accepted = [side for side in choices if side > previous]
        if accepted:
            boundaries[number] = accepted[0]
            previous = accepted[0]
    return boundaries


def classify_nonlaw(side_index: int, text: str) -> str:
    if 9 <= side_index <= 16:
        return "About the Laws"
    if 17 <= side_index <= 44:
        return "Notes and modifications"
    lower = text.lower()
    if "notes and modifications" in lower:
        return "Notes and modifications"
    if "about the laws" in lower:
        return "About the Laws"
    if "video assistant referee (var) protocol" in lower:
        return "VAR protocol"
    if "fifa quality programme" in lower:
        return "FIFA Quality Programme"
    if "law changes 2026/27" in lower:
        return "Law changes"
    if re.search(r"(?im)^\s*glossary\s*$", text):
        return "Glossary"
    if "practical guidelines for match officials" in lower:
        return "Practical guidelines"
    if re.search(r"(?im)^\s*notes\s*$", text):
        return "Notes"
    if side_index < 45:
        return "Front matter"
    if side_index > 150:
        return "Other post-Law 17 material"
    return "Unresolved"


def main() -> None:
    laws_pdf = RAW / "Laws of the Game 2026_27_double pages.pdf"
    with fitz.open(laws_pdf) as pdf:
        sides = split_spread_text(pdf)

    boundaries = find_law_boundaries(sides)
    final_by_side: dict[int, str] = {}
    for side_index, _physical, _name, text in sides:
        boundaries_before = [number for number, start in boundaries.items() if side_index >= start]
        if boundaries_before:
            final_by_side[side_index] = str(boundaries_before[-1])
        else:
            final_by_side[side_index] = classify_nonlaw(side_index, text)

    # After a split boundary, a side before the next boundary remains in the earlier Law.
    for number in range(1, 17):
        if number in boundaries and number + 1 in boundaries:
            for side_index in range(boundaries[number], boundaries[number + 1]):
                final_by_side[side_index] = str(number)
    if 17 in boundaries:
        for side_index in range(boundaries[17], len(sides) + 1):
            final_by_side[side_index] = str(17)

    # Replace post-Law-17 ranges with their own headings and carry each heading to following sides.
    if 17 in boundaries:
        post_state = "VAR protocol"
        for side_index, _physical, _name, text in sides:
            if side_index <= 150:
                continue
            part = classify_nonlaw(side_index, text)
            if part in ("VAR protocol", "FIFA Quality Programme", "Law changes", "Glossary", "Practical guidelines", "Notes"):
                post_state = part
            final_by_side[side_index] = post_state

    print("PAGE-TO-LAW TABLE — title-only boundaries and disagreements")
    print("side\tphysical_page\tbook_page\theader\ttitle_block\tfinal")
    disagreement_count = 0
    for side_index, physical_page, side_name, text in sides:
        book_page = printed_page(physical_page, side_name)
        header = header_law(text)
        title = title_block_law(text)
        final = final_by_side[side_index]
        if header and header != final:
            disagreement_count += 1
            print("\t".join((str(side_index), f"{physical_page}:{side_name}", str(book_page), header or "-", title or "-", str(final))))
    print(f"raw-header disagreements: {disagreement_count}")
    print("contents parser: dropped (title-block boundaries are used)")

    print("\nLAW BOUNDARY TABLE")
    print("law\tfirst_side\tphysical_page\tbook_page")
    for number in range(1, 18):
        if number not in boundaries:
            continue
        side_index = boundaries[number]
        _side, physical_page, side_name, _text = sides[side_index - 1]
        print(f"Law {number}\t{side_index}\t{physical_page}:{side_name}\t{printed_page(physical_page, side_name)}")

    graphics: list[tuple[int, str, int, str]] = []
    for side_index, physical_page, side_name, text in sides:
        if final_by_side[side_index] == "Notes and modifications":
            continue
        clean = re.sub(r"\s+", " ", text).strip()
        words = word_count(clean)
        headings = [pair for pair in numbered_heading_candidates(text) if short_heading(pair[1])]
        if words < 25 and not headings and not is_full_sentence(clean):
            graphics.append((side_index, f"{physical_page}:{side_name}", words, clean[:60]))

    print("\nGRAPHICS-LIKE SIDES — proposed exclusion list")
    print("side\tpage\tword_count\tfirst_60_characters")
    for side_index, page, words, preview in graphics:
        print(f"{side_index}\t{page}\t{words}\t{preview}")
    print(f"candidate count: {len(graphics)}")

    heading_counts = {str(number): 0 for number in range(1, 18)}
    other_counts: dict[str, int] = {}
    for number in range(1, 18):
        if number not in boundaries:
            continue
        start = boundaries[number]
        end = boundaries[number + 1] if number + 1 in boundaries else 151
        expected = 1
        count = 0
        for side_index, _physical, _name, text in sides:
            if start <= side_index < end:
                for candidate_number, title in numbered_heading_candidates(text):
                    if candidate_number == str(expected) and short_heading(title):
                        count += 1
                        expected += 1
        heading_counts[str(number)] = count

    for side_index, _physical, _name, text in sides:
        part = classify_nonlaw(side_index, text)
        if part not in ("Front matter", "Unresolved", "About the Laws"):
            continue
        if part not in other_counts:
            other_counts[part] = 0
        expected = 1
        count = 0
        for candidate_number, title in numbered_heading_candidates(text):
            if candidate_number == str(expected) and short_heading(title):
                count += 1
                expected += 1
        other_counts[part] += count

    print("\nNUMBERED-HEADING COUNTS")
    print("part\tcount")
    for number in range(1, 18):
        print(f"Law {number}\t{heading_counts[str(number)]}")

    part_order = ["About the Laws", "Notes and modifications", "VAR protocol", "FIFA Quality Programme", "Law changes", "Glossary", "Practical guidelines", "Notes"]
    part_counts = {name: 0 for name in part_order}
    for side_index, _physical, _name, text in sides:
        part = final_by_side[side_index]
        if part not in part_counts:
            continue
        expected = 1
        for candidate_number, title in numbered_heading_candidates(text):
            if candidate_number == str(expected) and short_heading(title):
                part_counts[part] += 1
                expected += 1
    for name in part_order:
        print(f"{name}\t{part_counts[name]}")

    print("\nSIDES PER LAW")
    print("part\tfirst_side\tlast_side\tside_count")
    for number in range(1, 18):
        if number not in boundaries:
            continue
        start = boundaries[number]
        end = boundaries[number + 1] if number + 1 in boundaries else 151
        count = sum(1 for side in final_by_side if final_by_side[side] == str(number))
        print(f"Law {number}\t{start}\t{end - 1}\t{count}")

    print("\nUNRESOLVED SIDES")
    unresolved = [(side, _physical, name, str(final_by_side[side])) for side, _physical, name, _text in sides
                  if final_by_side[side] in ("Unresolved", "Other post-Law 17 material")]
    print("side\tpage\treason")
    for side, physical, name, reason in unresolved:
        print(f"{side}\t{physical}:{name}\t{reason}")
    print(f"unresolved side count: {len(unresolved)}")

    json_sides = []
    for side_index, physical_page, side_name, text in sides:
        json_sides.append({
            "side_index": side_index,
            "physical_page": physical_page,
            "side_name": side_name,
            "book_page": printed_page(physical_page, side_name),
            "part": final_by_side[side_index],
        })
    map_payload = {
        "source_pdf": "Laws of the Game 2026_27_double pages.pdf",
        "law_boundaries": {str(number): boundaries[number] for number in range(1, 18) if number in boundaries},
        "sides": json_sides,
    }
    PROCESSED.mkdir(parents=True, exist_ok=True)
    (PROCESSED / "page_law_map.json").write_text(json.dumps(map_payload, indent=2), encoding="utf-8")

    md = (PROCESSED / "laws_book.md").read_text(encoding="utf-8")
    law12_start = md.find("## Law 12")
    print("\nACTUAL FIRST 40 LINES — Law 12")
    if law12_start >= 0:
        print("\n".join(md[law12_start:].splitlines()[:40]))


if __name__ == "__main__":
    main()
