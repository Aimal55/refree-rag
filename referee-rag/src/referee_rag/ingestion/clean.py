from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

MARKER_RE = re.compile(r"^<!-- page:(\d+) side:(left|right) -->$", re.M)
PAGE_RE = re.compile(r"^<!-- page:(\d+) -->$", re.M)
RUNNING_HEADER_RE = re.compile(
    r"^.*Laws of the Game\s+2026/27\s*\|.*$",
    re.I,
)
HEADER_TITLE_RE = re.compile(
    r"^.*Laws of the Game\s+2026/27\s*\|\s*Law\s*(\d+)\s*\|\s*(.+?)\s*$",
    re.I,
)
NUMBERED_HEADING_RE = re.compile(r"^#{0,2}\s*(\d+)\.\s+(.{3,100})$", re.M)
CONTROL_CHARACTER_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
CONTROL_BULLET_RE = re.compile(r"^([ \t]*)\x07+[ \t]*(.*)$")
IFAB_TRIAL_HEADING_RE = re.compile(
    r"^#{1,6}\s+.*\bIFAB\b.*\bTRIALS?\b",
    re.I,
)
IFAB_TOKEN_RE = re.compile(r"\b(?:IFAB|JFAB|1FAB)\b", re.I)
LOGO_ONLY_RE = re.compile(
    r"^(?:\d{1,3}\s+)?(?:IFAB|JFAB|1FAB|THE IFAB|"
    r"THE INTERNATIONAL FOOTBALL ASSOCIATION BOARD|"
    r"(?:IFAB|JFAB|1FAB) THE INTERNATIONAL FOOTBALL ASSOCIATION BOARD)"
    r"(?:\s+\d{1,3})?$",
    re.I,
)
WEBSITE_LINE_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?theifab\.com/?$",
    re.I,
)
ADDRESS_LINE_RE = re.compile(
    r"^(?:THE INTERNATIONAL FOOTBALL ASSOCIATION BOARD\s+)?"
    r"M[UÜ�]NSTERGASSE\s+9(?:\s*[,;]\s*|\s+).*$",
    re.I,
)
CIRCULAR_NUMBER_RE = re.compile(r"^CIRCULAR(?:\s+NO\.?)?\s+\d{1,3}\.?$", re.I)
ZURICH_REFERENCE_RE = re.compile(r"^ZURICH,\s*.+\bSEC\s*/\s*[A-Z0-9/-]+\s*$", re.I)
PAGE_COUNTER_RE = re.compile(r"^\d{1,3}\s*/\s*\d{1,3}$")
VERB_LIKE_WORDS = {
    "apply", "applies", "applied", "allow", "allows", "allowed", "be", "been",
    "being", "can", "could", "decide", "decides", "determine", "determines",
    "do", "does", "did", "give", "gives", "has", "have", "had", "is", "are",
    "was", "were", "may", "might", "must", "need", "needs", "permit",
    "permits", "permitted", "provide", "provides", "provided", "require",
    "requires", "required", "shall", "should", "state", "states", "will",
    "would",
}
SENTENCE_PUNCTUATION_RE = re.compile(r"[.!?,;:]")

EXPECTED_HEADING_COUNTS = {
    1: 14,
    2: 3,
    3: 10,
    4: 6,
    5: 7,
    6: 7,
    7: 5,
    8: 2,
    9: 2,
    10: 3,
    11: 4,
    12: 5,
    13: 3,
    14: 3,
    15: 2,
    16: 2,
    17: 2,
}


def word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]+(?:[-’'][A-Za-zÀ-ÖØ-öø-ÿ]+)*", text))


def _strip_markdown_and_edge_punctuation(line: str) -> str:
    value = re.sub(r"^\s{0,3}#{1,6}\s*", "", line.strip())
    value = re.sub(r"^\s*(?:[-*+>]\s*)+", "", value)
    value = re.sub(r"[*_`~]", "", value)
    value = re.sub(r"^[^\w]+|[^\w]+$", "", value, flags=re.UNICODE)
    return re.sub(r"\s+", " ", value).strip()


def classify_logo_footer_line(line: str) -> str | None:
    """Return the narrow logo/footer rule that permits this line to be removed."""
    normalized = _strip_markdown_and_edge_punctuation(line)
    if LOGO_ONLY_RE.fullmatch(normalized):
        return "a"
    if (
        WEBSITE_LINE_RE.fullmatch(normalized)
        or ADDRESS_LINE_RE.fullmatch(normalized)
        or CIRCULAR_NUMBER_RE.fullmatch(normalized)
        or ZURICH_REFERENCE_RE.fullmatch(normalized)
        or PAGE_COUNTER_RE.fullmatch(normalized)
    ):
        return "b"
    if (
        IFAB_TOKEN_RE.search(normalized)
        and word_count(normalized) <= 4
        and not SENTENCE_PUNCTUATION_RE.search(normalized)
        and not (
            set(re.findall(r"[A-Za-z]+", normalized.casefold()))
            & VERB_LIKE_WORDS
        )
        and not IFAB_TRIAL_HEADING_RE.match(line.strip())
    ):
        return "c"
    return None


def _known_cleaning_reason(line: str) -> str | None:
    if re.search(r"<!--.*?-->", line):
        return "markers"
    if RUNNING_HEADER_RE.match(line):
        return "headers"
    if re.match(r"^\d{1,3}$", line):
        return "page_numbers"
    if classify_logo_footer_line(line):
        return "logo_lines"
    if re.match(r"^Laws of the Game\s*2026/27$", line, re.I):
        return "headers"
    if PAGE_COUNTER_RE.fullmatch(line):
        return "page_numbers"
    return None


def is_full_sentence(text: str) -> bool:
    return any(re.search(r"[.!?]", line) and len(line.split()) >= 5 for line in text.splitlines())


def has_table_like_rules(text: str) -> bool:
    text_lower = text.lower()
    real_sentence = any(
        re.search(r"\b(is|are|was|were|if|must|shall|should|when)\b", line, re.I)
        for line in text_lower.splitlines()
        if len(line.split()) >= 5
    )
    clause_row = any(
        "|" in line
        and re.search(r"\b\d+\.\d+\b", line)
        and re.search(r"\b(offence|sanction|restart|free kick|caution|sending-off)\b", line, re.I)
        for line in text.splitlines()
    )
    return real_sentence or clause_row


def short_heading(title: str) -> bool:
    clean = re.sub(r"\s+", " ", title).strip()
    return len(clean.split()) <= 12 and not re.search(r"[.!?;:]", clean)


def split_book_sides(markdown: str) -> list[dict[str, object]]:
    markers = list(MARKER_RE.finditer(markdown))
    if not markers:
        return []

    sides: list[dict[str, object]] = []
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(markdown)
        segment = markdown[marker.end():end]
        sides.append(
            {
                "side": index + 1,
                "page": int(marker.group(1)),
                "side_name": marker.group(2),
                "raw": segment,
            }
        )
    return sides


def split_circular_pages(markdown: str) -> list[dict[str, object]]:
    markers = list(PAGE_RE.finditer(markdown))
    if not markers:
        return [{"page": 0, "raw": markdown}]

    pages: list[dict[str, object]] = []
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(markdown)
        pages.append({"page": int(marker.group(1)), "raw": markdown[marker.end():end]})
    return pages


def normalize_whitespace(lines: Iterable[str]) -> str:
    output: list[str] = []
    previous = ""
    previous_heading = False

    for raw_line in lines:
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            if output and output[-1] != "":
                output.append("")
            previous = ""
            previous_heading = False
            continue

        bullet = re.match(r"^(-|[*+])\s+", line)
        heading = re.match(r"^#{1,6}\s", line)
        previous_bullet = bool(output and re.match(r"^(-|[*+])\s+", output[-1]))

        if (
            output
            and previous
            and not bullet
            and not heading
            and not previous_bullet
            and not previous_heading
            and not re.search(r"[.!?:;]$", previous)
        ):
            output[-1] = output[-1] + " " + line
        else:
            output.append(line)
        previous = line
        previous_heading = bool(heading)

    while output and output[-1] == "":
        output.pop()

    cleaned: list[str] = []
    for line in output:
        if cleaned and line and cleaned[-1] == "" and re.match(r"^(-|[*+])\s+", line):
            cleaned.append(line)
        else:
            cleaned.append(line)

    return "\n".join(cleaned).strip()


def sanitize_control_characters(text: str) -> str:
    lines: list[str] = []
    for line in text.splitlines():
        bullet = CONTROL_BULLET_RE.match(line)
        if bullet:
            prefix, content = bullet.groups()
            content = content.strip()
            if content and not content.startswith(("*", "#")):
                line = f"{prefix}- {content}"
            else:
                line = f"{prefix}{content}"
        lines.append(CONTROL_CHARACTER_RE.sub("", line))
    return "\n".join(lines)


def clean_common_with_audit(text: str) -> tuple[str, Counter[str]]:
    text = text.replace("\u00ad", "")
    text = sanitize_control_characters(text)
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)

    cleaned_lines: list[str] = []
    removed_words: Counter[str] = Counter()
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            cleaned_lines.append("")
            continue
        reason = _known_cleaning_reason(line)
        if reason:
            removed_words[reason] += word_count(line)
            continue
        cleaned_lines.append(line)

    return normalize_whitespace(cleaned_lines), removed_words


def clean_common(text: str) -> str:
    return clean_common_with_audit(text)[0]


def clean_circular_with_audit(text: str) -> tuple[str, Counter[str]]:
    text, removed_words = clean_common_with_audit(text)
    lines = []
    for line in text.splitlines():
        if re.match(r"^To all national football associations and confederations\s*$", line, re.I):
            removed_words["headers"] += word_count(line)
            continue
        lines.append(line)
    return normalize_whitespace(lines), removed_words


def clean_circular(text: str) -> str:
    return clean_circular_with_audit(text)[0]


def part_and_status(side: int) -> tuple[str, str]:
    if 1 <= side <= 6:
        return "cover", "cover"
    if 7 <= side <= 8:
        return "contents", "contents"
    if 9 <= side <= 16:
        return "about", "notes_general"
    if 17 <= side <= 44:
        if 17 <= side <= 21:
            return "notes", "notes_general"
        if 22 <= side <= 40:
            return "notes", "protocol"
        return "notes", "trial"
    if 45 <= side <= 150:
        return "law", "law"
    if 151 <= side <= 162:
        return "var_protocol", "var_protocol"
    if 163 <= side <= 166:
        return "quality_programme", "quality_programme"
    if 167 <= side <= 194:
        return "law_changes", "law_changes"
    if 195 <= side <= 208:
        return "glossary", "glossary"
    if 209 <= side <= 240:
        return "practical_guidelines", "guidelines"
    return "notes_blank", "blank"


def derive_law_title(text_by_side: dict[int, str], law: int) -> str:
    for text in text_by_side.values():
        match = HEADER_TITLE_RE.search(text)
        if match and int(match.group(1)) == law:
            return re.sub(r"\s+", " ", match.group(2)).strip()
    return ""


def find_law_for_side(side: int, boundaries: dict[int, int]) -> int | None:
    law = None
    for number in range(1, 18):
        if side >= boundaries[number]:
            law = number
    return law


def clean_law_records(markdown: str, map_path: Path) -> tuple[list[dict[str, object]], int]:
    map_data = json.loads(map_path.read_text(encoding="utf-8"))
    boundaries = {int(number): side for number, side in map_data["law_boundaries"].items()}
    raw_sides = split_book_sides(markdown)

    records: list[dict[str, object]] = []
    raw_total = 0

    raw_text_by_side = {int(side["side"]): str(side["raw"]) for side in raw_sides}
    law_titles: dict[int, str] = {
        law: derive_law_title(raw_text_by_side, law) for law in range(1, 18)
    }

    for raw_side in raw_sides:
        side = int(raw_side["side"])
        raw_text = str(raw_side["raw"])
        raw_total += word_count(raw_text)
        text = clean_common(raw_text)
        part, status = part_and_status(side)
        if 241 <= side <= 262:
            text = "\n".join(
                line for line in text.splitlines()
                if line.strip() not in ("Notes", "## Notes")
            ).strip()

        law = find_law_for_side(side, boundaries) if part == "law" else None
        if 241 <= side <= 262:
            status = "blank" if word_count(text) == 0 else status
        if 17 <= side <= 44:
            pass
        elif status not in ("blank", "cover", "contents") and word_count(text) == 0:
            status = "blank"
        if side in {80, 118, 195, 209, 216}:
            status = "graphic"

        if 17 <= side <= 44:
            status = status
        elif status not in ("blank", "cover", "contents"):
            headings = []
            for match in NUMBERED_HEADING_RE.finditer(text):
                if short_heading(match.group(2)):
                    headings.append(match.group(0))
            words = word_count(text)
            if words <= 3 and not headings:
                status = "blank" if words == 0 else "graphic"
            elif (
                word_count(text) < 25
                and not headings
                and not is_full_sentence(text)
                and not has_table_like_rules(text)
                and not has_table_like_rules(raw_text)
            ):
                status = "graphic"

        records.append(
            {
                "side": side,
                "page": int(raw_side["page"]),
                "part": part,
                "law": law,
                "law_title": law_titles.get(law, "") if law else None,
                "status": status,
                "text": text,
                "word_count": word_count(text),
            }
        )

    return records, raw_total


def clean_circular_records(markdown: str) -> tuple[list[dict[str, object]], int]:
    pages = split_circular_pages(markdown)
    records: list[dict[str, object]] = []
    raw_total = 0

    for page_index, raw_page in enumerate(pages, start=1):
        raw_text = str(raw_page["raw"])
        raw_total += word_count(raw_text)
        records.append(
            {
                "page": page_index,
                "text": clean_circular(raw_text),
                "word_count": word_count(clean_circular(raw_text)),
            }
        )

    return records, raw_total


def write_jsonl(path: Path, records: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def recompute_heading_counts(records: Iterable[dict[str, object]]) -> dict[int, int]:
    counts = Counter()
    expected_by_law = {law: 1 for law in EXPECTED_HEADING_COUNTS}
    for record in records:
        law = record.get("law")
        if not isinstance(law, int):
            continue
        text = str(record.get("text", ""))
        expected = expected_by_law[law]
        for match in NUMBERED_HEADING_RE.finditer(text):
            number = int(match.group(1))
            title = match.group(2)
            if number == expected and short_heading(title):
                counts[law] += 1
                expected += 1
                expected_by_law[law] = expected
    return dict(counts)


def validate(records: list[dict[str, object]]) -> dict[str, object]:
    control_counts = Counter(
        ord(character)
        for record in records
        for character in CONTROL_CHARACTER_RE.findall(str(record.get("text", "")))
    )
    if control_counts:
        rendered = ", ".join(
            f"U+{code:04X}:{count}" for code, count in sorted(control_counts.items())
        )
        raise ValueError(f"Cleaned records contain control characters: {rendered}")

    differences = {
        law: recompute_heading_counts(records).get(law, 0)
        for law in EXPECTED_HEADING_COUNTS
        if recompute_heading_counts(records).get(law, 0) != EXPECTED_HEADING_COUNTS[law]
    }
    running_header_hits = sum("Laws of the Game 2026/27 |" in str(record["text"]) for record in records)
    marker_hits = sum("<!--" in str(record["text"]) for record in records)
    return {
        "running_header_hits": running_header_hits,
        "marker_hits": marker_hits,
        "control_character_hits": sum(control_counts.values()),
        "heading_differences": differences,
    }
