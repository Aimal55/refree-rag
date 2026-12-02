from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from .clean import EXPECTED_HEADING_COUNTS
from .headings import detect_headings

WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+(?:[-’'][A-Za-zÀ-ÖØ-öø-ÿ0-9]+)*")


@dataclass(frozen=True)
class ChunkSettings:
    max_tokens: int = 700
    hard_max_tokens: int = 1000
    min_tokens: int = 40
    chunking_strategy: str = "custom"
    chunking_version: str = "v1"


@dataclass(frozen=True)
class SourceLine:
    text: str
    side: int
    page: int
    line_index: int


@dataclass
class Block:
    lines: list[SourceLine]
    subheading: str | None = None

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines).strip()


@dataclass
class Draft:
    section: int
    section_title: str
    heading_path: list[str]
    lines: list[SourceLine] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines).strip()


def estimate_tokens(text: str) -> int:
    return math.ceil(len(WORD_RE.findall(text)) * 1.3)


def _law_title(result: dict[str, list[dict[str, Any]]], records: list[dict[str, Any]], law: int) -> str:
    for item in result["title_block_lines"]:
        title = str(item["text"]).strip()
        if not re.fullmatch(r"Law(?:\s+\d+)?", title, re.I):
            return title
    for record in records:
        if record.get("law") == law and record.get("law_title"):
            return str(record["law_title"]).strip()
    return ""


def _event_maps(
    result: dict[str, list[dict[str, Any]]],
) -> tuple[dict[tuple[int, int], dict[str, Any]], set[tuple[int, int]]]:
    events: dict[tuple[int, int], dict[str, Any]] = {}
    title_positions: set[tuple[int, int]] = set()
    for heading in result["headings"]:
        events[(int(heading["side"]), int(heading["line_index"]))] = heading
    for title in result["title_block_lines"]:
        if title["side"] is not None and title["line_index"] is not None:
            title_positions.add((int(title["side"]), int(title["line_index"])))
    return events, title_positions


def _collect_source(
    records: list[dict[str, Any]],
    events: dict[tuple[int, int], dict[str, Any]],
    title_positions: set[tuple[int, int]],
    law: int,
) -> tuple[list[SourceLine], int]:
    lines: list[SourceLine] = []
    eligible_word_count = 0
    candidates = sorted(records, key=lambda record: int(record["side"]))
    previous_side_had_content = False

    for record in candidates:
        side = int(record["side"])
        if not 45 <= side <= 150 or record.get("law") != law:
            continue
        if record.get("status") != "law" or int(record.get("word_count", 0)) <= 3:
            previous_side_had_content = False
            continue

        side_lines = str(record.get("text", "")).splitlines()
        kept_side_lines: list[SourceLine] = []
        for line_index, line in enumerate(side_lines):
            if (side, line_index) in title_positions:
                continue
            source_line = SourceLine(
                text=line.rstrip(),
                side=side,
                page=int(record["page"]),
                line_index=line_index,
            )
            kept_side_lines.append(source_line)

        if not kept_side_lines:
            continue
        if (
            lines
            and previous_side_had_content
            and kept_side_lines[0].text
            and lines[-1].text
            and not re.match(r"^\s*(?:[-*+]|\d+[.)])\s+", kept_side_lines[0].text)
            and not re.match(r"^\s*(?:[-*+]|\d+[.)])\s+", lines[-1].text)
        ):
            lines.append(SourceLine("", side, int(record["page"]), -1))
        lines.extend(kept_side_lines)
        eligible_word_count += len(WORD_RE.findall("\n".join(line.text for line in kept_side_lines)))
        previous_side_had_content = True

    return lines, eligible_word_count


def _blocks(lines: list[SourceLine]) -> list[Block]:
    result: list[Block] = []
    current: list[SourceLine] = []
    for line in lines:
        if not line.text.strip():
            if current:
                result.append(Block(current))
                current = []
        else:
            current.append(line)
    if current:
        result.append(Block(current))

    attached: list[Block] = []
    for block in result:
        if block.text.startswith("*") and attached:
            attached[-1].lines.extend(block.lines)
        else:
            attached.append(block)
    return attached


def _render_draft(
    law_title: str,
    section: int,
    section_title: str,
    blocks: list[Block],
    law_number: int | None = None,
    preamble: list[SourceLine] | None = None,
    section_line: SourceLine | None = None,
    subheading_line: SourceLine | None = None,
    extra_heading_path: list[str] | None = None,
) -> Draft:
    law_path = f"Law {law_number} ({law_title})" if law_number is not None else f"Law {law_title}"
    heading_path = [law_path]
    if section:
        heading_path.append(f"{section}. {section_title}")
    elif section_title:
        heading_path.append(section_title)
    if extra_heading_path:
        heading_path.extend(extra_heading_path)

    output: list[SourceLine] = []
    if preamble:
        output.extend(preamble)
        output.append(SourceLine("", preamble[-1].side, preamble[-1].page, -1))
    if section:
        if section_line is not None:
            output.append(section_line)
        elif blocks:
            first = blocks[0].lines[0]
            output.append(SourceLine(f"## {section}. {section_title}", first.side, first.page, -1))
    if subheading_line is not None:
        output.append(subheading_line)
    for block in blocks:
        output.extend(block.lines)
        output.append(SourceLine("", block.lines[-1].side, block.lines[-1].page, -1))
    while output and not output[-1].text:
        output.pop()
    return Draft(section, section_title, heading_path, output)


def _units_for_section(
    section_lines: list[SourceLine],
    event_map: dict[tuple[int, int], dict[str, Any]],
    section_number: int,
) -> tuple[str, SourceLine | None, list[tuple[str | None, SourceLine | None, list[Block]]]]:
    section_heading = ""
    section_line: SourceLine | None = None
    body_lines: list[SourceLine] = []
    for line in section_lines:
        event = event_map.get((line.side, line.line_index))
        if event and event["level"] == "section":
            section_heading = str(event["text"])
            section_line = line
        else:
            body_lines.append(line)

    groups: list[tuple[str | None, SourceLine | None, list[Block]]] = []
    current_name: str | None = None
    current_heading: SourceLine | None = None
    current_blocks: list[Block] = []
    current_lines: list[SourceLine] = []

    def flush_block() -> None:
        nonlocal current_lines
        if current_lines:
            block = Block(current_lines)
            first_text = block.lines[0].text.lstrip("\x07").lstrip()
            if first_text.startswith("*") and current_blocks:
                current_blocks[-1].lines.extend(block.lines)
            else:
                current_blocks.append(block)
            current_lines = []

    def flush_unit() -> None:
        nonlocal current_blocks, current_name, current_heading
        flush_block()
        if current_blocks:
            groups.append((current_name, current_heading, current_blocks))
        current_blocks = []
        current_name = None
        current_heading = None

    for line in body_lines:
        if not line.text.strip():
            flush_block()
            continue
        event = event_map.get((line.side, line.line_index))
        if event and event["level"] == "subheading" and int(event.get("section", -1)) == section_number:
            flush_unit()
            current_name = str(event["text"])
            current_heading = line
            current_lines = [line]
        else:
            current_lines.append(line)
    flush_unit()

    return section_heading, section_line, groups


def _split_unit(
    law: int,
    law_title: str,
    section: int,
    section_title: str,
    subheading: str | None,
    subheading_line: SourceLine | None,
    blocks: list[Block],
    settings: ChunkSettings,
    section_line: SourceLine | None,
) -> list[Draft]:
    if not blocks:
        return []

    result: list[Draft] = []
    current: list[Block] = []
    content_blocks = blocks
    if subheading_line is not None and content_blocks:
        first_block = content_blocks[0]
        if first_block.lines and first_block.lines[0] == subheading_line:
            remaining = first_block.lines[1:]
            content_blocks = ([Block(remaining)] if remaining else []) + content_blocks[1:]

    for block in content_blocks:
        candidate = _render_draft(
            law_title,
            section,
            section_title,
            current + [block],
            law_number=law,
            section_line=section_line,
            subheading_line=subheading_line,
        )
        if estimate_tokens(candidate.text) <= settings.max_tokens:
            current.append(block)
            continue
        if current:
            result.append(
                _render_draft(
                    law_title, section, section_title, current,
                    law_number=law,
                    section_line=section_line, subheading_line=subheading_line,
                )
            )
            current = []
        single = _render_draft(
            law_title, section, section_title, [block],
            law_number=law,
            section_line=section_line, subheading_line=subheading_line,
        )
        if estimate_tokens(single.text) > settings.hard_max_tokens:
            raise ValueError(
                f"Law {law} section {section} has an indivisible block over hard_max_tokens"
            )
        current = [block]
    if current:
        result.append(
            _render_draft(
                law_title, section, section_title, current,
                law_number=law,
                section_line=section_line, subheading_line=subheading_line,
            )
        )

    if subheading:
        for draft in result:
            if subheading not in draft.heading_path:
                draft.heading_path.append(subheading)
    return result


def _pack_section_units(
    law: int,
    law_title: str,
    section: int,
    section_title: str,
    section_line: SourceLine | None,
    units: list[tuple[str | None, SourceLine | None, list[Block]]],
    settings: ChunkSettings,
) -> list[Draft]:
    result: list[Draft] = []
    current_blocks: list[Block] = []
    current_headings: list[str] = []

    def flush() -> None:
        nonlocal current_blocks, current_headings
        if current_blocks:
            draft = _render_draft(
                law_title,
                section,
                section_title,
                current_blocks,
                law_number=law,
                section_line=section_line,
                extra_heading_path=current_headings,
            )
            result.append(draft)
        current_blocks = []
        current_headings = []

    for subheading, subheading_line, blocks in units:
        unit_text = _render_draft(
            law_title,
            section,
            section_title,
            blocks,
            law_number=law,
            section_line=section_line,
        )
        if estimate_tokens(unit_text.text) > settings.max_tokens:
            flush()
            result.extend(
                _split_unit(
                    law,
                    law_title,
                    section,
                    section_title,
                    subheading,
                    subheading_line,
                    blocks,
                    settings,
                    section_line,
                )
            )
            continue

        candidate = _render_draft(
            law_title,
            section,
            section_title,
            current_blocks + blocks,
            law_number=law,
            section_line=section_line,
        )
        if current_blocks and estimate_tokens(candidate.text) > settings.max_tokens:
            flush()
        current_blocks.extend(blocks)
        if subheading and subheading not in current_headings:
            current_headings.append(subheading)

    flush()
    return result


def _merge_small(drafts: list[Draft], settings: ChunkSettings) -> list[Draft]:
    result = list(drafts)
    index = 0
    while index < len(result):
        if estimate_tokens(result[index].text) >= settings.min_tokens or len(result) == 1:
            index += 1
            continue
        if index > 0 and result[index - 1].section == result[index].section:
            combined = result[index - 1].lines + [SourceLine("", result[index].lines[0].side, result[index].lines[0].page, -1)] + result[index].lines
            if estimate_tokens("\n".join(line.text for line in combined)) <= settings.max_tokens:
                result[index - 1].lines = combined
                result[index - 1].heading_path.extend(
                    item for item in result[index].heading_path if item not in result[index - 1].heading_path
                )
                result.pop(index)
                index = max(0, index - 1)
                continue
        if index + 1 < len(result) and result[index + 1].section == result[index].section:
            combined = result[index].lines + [SourceLine("", result[index + 1].lines[0].side, result[index + 1].lines[0].page, -1)] + result[index + 1].lines
            if estimate_tokens("\n".join(line.text for line in combined)) <= settings.max_tokens:
                result[index].lines = combined
                result[index].heading_path.extend(
                    item for item in result[index + 1].heading_path if item not in result[index].heading_path
                )
                result.pop(index + 1)
                continue
        index += 1
    return result


def _draft_to_chunk(
    draft: Draft,
    law: int,
    law_title: str,
    part_index: int,
    n_parts: int,
    settings: ChunkSettings,
) -> dict[str, Any]:
    text = draft.text
    token_count = estimate_tokens(text)
    if token_count > settings.hard_max_tokens:
        raise ValueError(f"Law {law} section {draft.section} part exceeds hard_max_tokens: {token_count}")
    if not text:
        raise ValueError(f"Law {law} section {draft.section} produced empty text")
    clause = f"{law}.{draft.section}"
    section_title = draft.section_title
    context = (
        f"Law {law} ({law_title}), section {draft.section}: {section_title}."
        if draft.section
        else f"Law {law} ({law_title}), introduction."
    )
    pages = [line.page for line in draft.lines if line.text.strip()]
    return {
        "id": f"laws_book:L{law}:S{draft.section}:p{part_index}",
        "source": "laws_book",
        "part": "law",
        "status": "law",
        "law": law,
        "law_title": law_title,
        "section": draft.section,
        "section_title": section_title,
        "clause": clause,
        "heading_path": draft.heading_path,
        "text": text,
        "context": context,
        "page_start": min(pages),
        "page_end": max(pages),
        "part_index": part_index,
        "n_parts": n_parts,
        "token_count": token_count,
        "chunking_strategy": settings.chunking_strategy,
        "chunking_version": settings.chunking_version,
    }


def chunk_law(
    side_records: Iterable[dict[str, Any]],
    law: int,
    settings: ChunkSettings | None = None,
) -> list[dict[str, Any]]:
    settings = settings or ChunkSettings()
    records = sorted(list(side_records), key=lambda record: int(record["side"]))
    detected = detect_headings(records, law)
    section_headings = [heading for heading in detected["headings"] if heading["level"] == "section"]
    expected_count = EXPECTED_HEADING_COUNTS[law]
    if len(section_headings) != expected_count or detected["rejected"]:
        raise ValueError(
            f"Law {law} heading validation failed: "
            f"sections={len(section_headings)}/{expected_count}; rejected={detected['rejected']}"
        )

    law_title = _law_title(detected, records, law)
    event_map, title_positions = _event_maps(detected)
    source_lines, _ = _collect_source(records, event_map, title_positions, law)

    sections: dict[int, list[SourceLine]] = {}
    preamble: list[SourceLine] = []
    active_section: int | None = None
    for line in source_lines:
        event = event_map.get((line.side, line.line_index))
        if event and event["level"] == "section":
            active_section = int(event["number"])
            sections[active_section] = [line]
        elif active_section is None:
            preamble.append(line)
        else:
            sections[active_section].append(line)

    drafts_by_section: dict[int, list[Draft]] = {}
    if preamble and estimate_tokens("\n".join(line.text for line in preamble)) > 60:
        drafts_by_section[0] = [
            Draft(0, "Introduction", [f"Law {law_title}", "Introduction"], preamble)
        ]
        preamble_for_section_one: list[SourceLine] = []
    else:
        preamble_for_section_one = preamble

    for section in section_headings:
        number = int(section["number"])
        title, section_line, units = _units_for_section(sections[number], event_map, number)
        unit_drafts: list[Draft] = []
        all_blocks = [block for _, _, blocks in units for block in blocks]
        extra_paths = [name for name, _, _ in units if name]
        whole_section = _render_draft(
            law_title,
            number,
            title,
            all_blocks,
            law_number=law,
            section_line=section_line,
            extra_heading_path=extra_paths,
        )
        if estimate_tokens(whole_section.text) <= settings.max_tokens:
            unit_drafts = [whole_section]
        else:
            unit_drafts = _pack_section_units(
                law, law_title, number, title, section_line, units, settings
            )
        if not unit_drafts:
            fallback = _render_draft(
                law_title, number, title, [], law_number=law, section_line=section_line,
            )
            unit_drafts = [fallback]
        if number == 1 and preamble_for_section_one:
            unit_drafts[0].lines = (
                preamble_for_section_one
                + [SourceLine("", preamble_for_section_one[-1].side, preamble_for_section_one[-1].page, -1)]
                + unit_drafts[0].lines
            )
            if estimate_tokens(unit_drafts[0].text) > settings.max_tokens and len(unit_drafts) == 1:
                unit_drafts = _split_unit(
                    law,
                    law_title,
                    number,
                    title,
                    None,
                    None,
                    all_blocks,
                    settings,
                    section_line,
                )
                if unit_drafts:
                    unit_drafts[0].lines = (
                        preamble_for_section_one
                        + [SourceLine("", preamble_for_section_one[-1].side, preamble_for_section_one[-1].page, -1)]
                        + unit_drafts[0].lines
                    )
        unit_drafts = _merge_small(unit_drafts, settings)
        drafts_by_section[number] = unit_drafts

    chunks: list[dict[str, Any]] = []
    for section_number, drafts in drafts_by_section.items():
        total_parts = len(drafts)
        for part_index, draft in enumerate(drafts, start=1):
            chunks.append(
                _draft_to_chunk(draft, law, law_title, part_index, total_parts, settings)
            )
    return chunks


def chunk_all_laws(
    side_records: Iterable[dict[str, Any]],
    settings: ChunkSettings | None = None,
) -> list[dict[str, Any]]:
    records = list(side_records)
    return [
        chunk
        for law in range(1, 18)
        for chunk in chunk_law(records, law, settings)
    ]
