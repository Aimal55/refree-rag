from __future__ import annotations

import re
from typing import Any, Iterable

from .clean import EXPECTED_HEADING_COUNTS, short_heading

MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
NUMBERED_TITLE_RE = re.compile(r"^(\d+)\.\s+(.+?)\s*$")
LAW_TITLE_LINE_RE = re.compile(r"^Law(?:\s+\d+)?$", re.I)


def detect_headings(
    side_records: Iterable[dict[str, Any]],
    law: int,
) -> dict[str, list[dict[str, Any]]]:
    """Return sequential section headings, sub-headings, title lines, and rejected headings."""
    expected = 1
    active_section: int | None = None
    headings: list[dict[str, Any]] = []
    title_block_lines: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    records = sorted(side_records, key=lambda record: int(record["side"]))

    for record in records:
        side = int(record["side"])
        if not 45 <= side <= 150:
            continue
        if record.get("status") in {"blank", "graphic"}:
            if record.get("law") != law:
                continue
            for line_index, line in enumerate(str(record.get("text", "")).splitlines()):
                match = MARKDOWN_HEADING_RE.match(line.strip())
                if match and LAW_TITLE_LINE_RE.match(match.group(2)):
                    title_block_lines.append(
                        {
                            "law": law,
                            "level": "title_block",
                            "text": match.group(2),
                            "number": None,
                            "side": side,
                            "line_index": line_index,
                        }
                    )
            continue
        if record.get("status") != "law" or record.get("law") != law:
            continue

        for line_index, line in enumerate(str(record.get("text", "")).splitlines()):
            match = MARKDOWN_HEADING_RE.match(line.strip())
            if not match:
                continue
            level_markers, title = match.groups()
            numbered = NUMBERED_TITLE_RE.match(title)

            if LAW_TITLE_LINE_RE.match(title):
                title_block_lines.append(
                    {
                        "law": law,
                        "level": "title_block",
                        "text": title,
                        "number": None,
                        "side": side,
                        "line_index": line_index,
                    }
                )
                continue

            if numbered:
                number = int(numbered.group(1))
                section_title = numbered.group(2).strip()
                if number != expected:
                    rejected.append(
                        {
                            "law": law,
                            "level": "rejected",
                            "text": title,
                            "number": number,
                            "side": side,
                            "line_index": line_index,
                            "reason": f"expected section number {expected}",
                        }
                    )
                    continue
                if not short_heading(section_title):
                    rejected.append(
                        {
                            "law": law,
                            "level": "rejected",
                            "text": title,
                            "number": number,
                            "side": side,
                            "line_index": line_index,
                            "reason": "section heading is not short",
                        }
                    )
                    continue
                headings.append(
                    {
                        "law": law,
                        "level": "section",
                        "text": section_title,
                        "number": number,
                        "side": side,
                        "line_index": line_index,
                    }
                )
                active_section = number
                expected += 1
                continue

            if active_section is None:
                title_block_lines.append(
                    {
                        "law": law,
                        "level": "title_block",
                        "text": title,
                        "number": None,
                        "side": side,
                        "line_index": line_index,
                    }
                )
            else:
                headings.append(
                    {
                        "law": law,
                        "level": "subheading",
                        "text": title,
                        "number": None,
                        "side": side,
                        "line_index": line_index,
                        "section": active_section,
                    }
                )

    expected_count = EXPECTED_HEADING_COUNTS.get(law)
    if expected_count is not None and expected - 1 < expected_count:
        rejected.append(
            {
                "law": law,
                "level": "rejected",
                "text": "",
                "number": None,
                "side": None,
                "line_index": None,
                "reason": f"missing section number {expected}",
            }
        )

    return {
        "headings": headings,
        "title_block_lines": title_block_lines,
        "rejected": rejected,
    }
