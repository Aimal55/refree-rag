from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable

from .chunk_custom import ChunkSettings, WORD_RE, estimate_tokens

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
NUMBERED_RE = re.compile(r"^(\d{1,2})\.\s+(.+?)\s*$")
LAW_BLOCK_RE = re.compile(r"^#{1,6}\s*Law\s+(\d+)\s*[-–]\s*(.+?)\s*$", re.I)

PROTOCOL_SLUGS = {
    "general_modifications",
    "time_limited_substitution_protocol",
    "off_field_treatment_assessment_protocol",
    "throw_in_goal_kick_countdown_protocol",
    "only_the_captain_guidelines",
    "guidelines_for_temporary_dismissals_sin_bins",
    "guidelines_for_return_substitutes",
    "additional_permanent_concussion_substitutions_protocol",
}
HEADING_QUOTES = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201b": "'",
        "\u02bc": "'",
        "\u02bb": "'",
        "\uff07": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u00ab": '"',
        "\u00bb": '"',
    }
)


@dataclass(frozen=True)
class Line:
    text: str
    page: int
    side: int | None = None


def slugify(value: str) -> str:
    value = normalize_heading_for_match(value)
    value = unicodedata.normalize("NFKD", value)
    value = "".join(char for char in value if not unicodedata.combining(char))
    value = value.replace("'", "").replace('"', "")
    value = re.sub(r"[\x00-\x1f]", "", value).lower()
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", value)).strip("_")


def normalize_heading_for_match(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).translate(HEADING_QUOTES)
    return re.sub(r"\s+", " ", value).strip().casefold()


def _title(line: str) -> str:
    match = HEADING_RE.match(line.strip())
    return match.group(2).strip() if match else line.strip()


def _word_count(text: str) -> int:
    return len(WORD_RE.findall(text))


def _book_lines(
    records: Iterable[dict[str, Any]],
    start: int,
    end: int,
) -> list[Line]:
    result: list[Line] = []
    selected = sorted(records, key=lambda record: int(record["side"]))
    previous_page: int | None = None
    for record in selected:
        side = int(record["side"])
        if not start <= side <= end:
            continue
        if record.get("status") in {"blank", "graphic"}:
            continue
        if int(record.get("word_count", 0)) <= 3:
            continue
        page = int(record["page"])
        if result and previous_page != page and result[-1].text.strip():
            result.append(Line("", page, side))
        result.extend(Line(line.rstrip(), page, side) for line in str(record["text"]).splitlines())
        previous_page = page
    return result


def _is_heading(line: Line) -> bool:
    return bool(HEADING_RE.match(line.text.strip()))


def _chunks_from_lines(
    *,
    source: str,
    part: str,
    status: str,
    clause: str,
    base_id: str,
    prefix: list[Line],
    body: list[Line],
    heading_path: list[str],
    section_title: str,
    settings: ChunkSettings,
    law: int | None = None,
    law_title: str | None = None,
    section: int | None = None,
    split_headings: bool = True,
    reject_split_heading: Any = None,
) -> list[dict[str, Any]]:
    prefix = [line for line in prefix if line.text.strip()]
    body = body[:]
    original = prefix + body
    if not any(line.text.strip() for line in original):
        return []

    if estimate_tokens("\n".join(line.text for line in original)) <= settings.max_tokens:
        drafts = [original]
        paths = [heading_path[:]]
    else:
        groups: list[list[Line]] = []
        current: list[Line] = []
        for line in body:
            is_split_heading = (
                split_headings
                and _is_heading(line)
                and (reject_split_heading is None or not reject_split_heading(line))
            )
            if is_split_heading and current:
                groups.append(current)
                current = [line]
            else:
                current.append(line)
        if current:
            groups.append(current)
        if not groups:
            groups = [[]]

        drafts = []
        paths = []
        current_groups: list[Line] = []
        current_path = heading_path[:]

        def append_draft(lines: list[Line], path: list[str]) -> None:
            if lines:
                drafts.append(lines)
                paths.append(path[:])

        def flush() -> None:
            nonlocal current_groups, current_path
            if current_groups:
                append_draft(prefix + current_groups, current_path)
            current_groups = []
            current_path = heading_path[:]

        for group in groups:
            candidate = prefix + current_groups + group
            if current_groups and estimate_tokens("\n".join(line.text for line in candidate)) > settings.max_tokens:
                flush()

            alone = prefix + group
            if estimate_tokens("\n".join(line.text for line in alone)) <= settings.max_tokens:
                current_groups.extend(group)
                current_path.extend(
                    title for title in (_title(line.text) for line in group if _is_heading(line))
                    if title not in current_path
                )
                continue

            flush()
            paragraphs: list[list[Line]] = []
            paragraph: list[Line] = []
            for line in group:
                if not line.text.strip():
                    if paragraph:
                        paragraphs.append(paragraph)
                        paragraph = []
                else:
                    paragraph.append(line)
            if paragraph:
                paragraphs.append(paragraph)
            if not paragraphs:
                paragraphs = [group]

            subheading = next((line for line in group if _is_heading(line)), None)
            if subheading is not None:
                paragraphs = [
                    [line for line in paragraph if line is not subheading]
                    for paragraph in paragraphs
                ]
                paragraphs = [paragraph for paragraph in paragraphs if paragraph]
            active: list[Line] = []
            active_path = heading_path[:]
            if subheading:
                active_path.append(_title(subheading.text))
            for paragraph in paragraphs:
                candidate = prefix + ([subheading] if subheading else []) + active + paragraph
                if active and estimate_tokens("\n".join(line.text for line in candidate)) > settings.max_tokens:
                    lines = prefix + ([subheading] if subheading else []) + active
                    append_draft(lines, active_path)
                    active = []
                single = prefix + ([subheading] if subheading else []) + paragraph
                if estimate_tokens("\n".join(line.text for line in single)) > settings.hard_max_tokens:
                    raise ValueError(f"Indivisible block exceeds hard_max_tokens in {base_id}")
                active.extend(paragraph)
            if active:
                lines = prefix + ([subheading] if subheading else []) + active
                append_draft(lines, active_path)
        flush()

    merged: list[tuple[list[Line], list[str]]] = []
    for lines, path in zip(drafts, paths):
        if (
            merged
            and estimate_tokens("\n".join(line.text for line in lines)) < settings.min_tokens
            and estimate_tokens(
                "\n".join(line.text for line in merged[-1][0] + [Line("", lines[0].page)] + lines)
            ) <= settings.max_tokens
        ):
            previous_lines, previous_path = merged[-1]
            previous_lines.extend([Line("", lines[0].page), *lines])
            previous_path.extend(item for item in path if item not in previous_path)
        else:
            merged.append((lines, path))

    chunks: list[dict[str, Any]] = []
    total = len(merged)
    for index, (lines, path) in enumerate(merged, start=1):
        text = "\n".join(line.text for line in lines).strip()
        token_count = estimate_tokens(text)
        if token_count > settings.hard_max_tokens:
            raise ValueError(f"Chunk exceeds hard_max_tokens: {base_id} p{index}={token_count}")
        if not text:
            raise ValueError(f"Empty chunk generated: {base_id}")
        pages = [line.page for line in lines if line.text.strip()]
        chunks.append(
            {
                "id": f"{base_id}:p{index}",
                "source": source,
                "part": part,
                "status": status,
                "law": law,
                "law_title": law_title,
                "section": section,
                "section_title": section_title,
                "clause": clause,
                "heading_path": path,
                "text": text,
                "context": "",
                "page_start": min(pages),
                "page_end": max(pages),
                "part_index": index,
                "n_parts": total,
                "token_count": token_count,
                "chunking_strategy": settings.chunking_strategy,
                "chunking_version": settings.chunking_version,
            }
        )
    return chunks


def _split_segments(lines: list[Line]) -> list[tuple[Line | None, list[Line]]]:
    segments: list[tuple[Line | None, list[Line]]] = []
    root: Line | None = None
    body: list[Line] = []
    for line in lines:
        if _is_heading(line):
            if root is not None or body:
                segments.append((root, body))
            root = line
            body = []
        else:
            body.append(line)
    if root is not None or body:
        segments.append((root, body))
    return segments


def _unique_slug(title: str, counts: Counter[str]) -> str:
    base = slugify(title) or "section"
    counts[base] += 1
    return base if counts[base] == 1 else f"{base}_{counts[base]}"


def chunk_notes(records: Iterable[dict[str, Any]], settings: ChunkSettings) -> list[dict[str, Any]]:
    lines = _book_lines(records, 17, 44)
    section_specs: list[tuple[str, str, str, list[Line]]] = []
    current_kind = "notes_general"
    current_clause = "notes:general"
    current_title = ""
    current_lines: list[Line] = []

    def flush() -> None:
        nonlocal current_lines
        if current_lines:
            section_specs.append((current_kind, current_clause, current_title, current_lines))
        current_lines = []

    for line in lines:
        match = HEADING_RE.match(line.text.strip())
        if match:
            title = match.group(2).strip()
            normalized_title = normalize_heading_for_match(title)
            slug = slugify(normalized_title)
            if slug not in PROTOCOL_SLUGS:
                slug = slug.replace("_and_", "_")
            if slug in PROTOCOL_SLUGS:
                flush()
                current_kind = "protocol"
                current_clause = f"notes:{slug}"
                current_title = title
            elif normalized_title == "the ifab's trials" or (
                "ifab" in slug and "trial" in slug
            ):
                flush()
                current_kind = "trial"
                current_clause = "notes:ifab_trials"
                current_title = title
            elif not current_title:
                current_title = title
        current_lines.append(line)
    flush()

    chunks: list[dict[str, Any]] = []
    for status, clause, title, section_lines in section_specs:
        first_heading = next((line for line in section_lines if _is_heading(line)), None)
        root_title = title or (_title(first_heading.text) if first_heading else "Notes")
        if first_heading is not None and status in {"protocol", "trial"}:
            body = [line for line in section_lines if line is not first_heading]
            prefix = [first_heading]
        else:
            prefix = []
            body = section_lines

        def reject_cross_reference(line: Line) -> bool:
            text = _title(line.text)
            return bool(
                re.match(r"(?:Law\s+\d+|\d+\.\d+\b|Reference to\b)", text, re.I)
            )

        parts = _chunks_from_lines(
            source="laws_book",
            part="notes",
            status=status,
            clause=clause,
            base_id=f"laws_book:{clause}",
            prefix=prefix,
            body=body,
            heading_path=[root_title],
            section_title=root_title,
            settings=settings,
            reject_split_heading=reject_cross_reference if status == "protocol" else None,
        )
        chunks.extend(parts)
    return chunks


def _metadata_from_heading(title: str) -> tuple[int | None, int | None, str | None]:
    law_match = re.match(r"Law\s+(\d+)\s*[-–:]", title, re.I)
    section_match = NUMBERED_RE.match(title)
    law = int(law_match.group(1)) if law_match else None
    section = int(section_match.group(1)) if section_match else None
    law_title = title[law_match.end():].strip() if law_match else None
    return law, section, law_title


def chunk_book_parts(
    records: Iterable[dict[str, Any]],
    settings: ChunkSettings,
) -> list[dict[str, Any]]:
    all_records = list(records)
    definitions = (
        ("about", 9, 16, "about"),
        ("var_protocol", 151, 162, "var_protocol"),
        ("quality_programme", 163, 166, "quality_programme"),
        ("law_changes", 167, 194, "law_changes"),
        ("glossary", 195, 208, "glossary"),
        ("practical_guidelines", 209, 240, "guidelines"),
    )
    output: list[dict[str, Any]] = []
    for part, start, end, status in definitions:
        lines = _book_lines(all_records, start, end)
        segments = _split_segments(lines)
        parent_titles: list[str] = []
        if segments and segments[0][0] and not any(
            line.text.strip() for line in segments[0][1]
        ):
            parent_titles.append(_title(segments[0][0].text))
            segments = segments[1:]
        slug_counts: Counter[str] = Counter()
        active_law: int | None = None
        for root, body in segments:
            if root is None:
                if not body:
                    continue
                title = part.replace("_", " ").title()
                prefix: list[Line] = []
                content = body
            else:
                title = _title(root.text)
                prefix = [root]
                content = body
            if part == "glossary":
                normalized = slugify(title)
                if not any(line.text.strip() for line in content):
                    if normalized == "glossary":
                        parent_titles = [title]
                    elif re.fullmatch(r"[a-z]", normalized):
                        parent_titles = parent_titles[:2] + [title]
                    elif title.lower().startswith("football "):
                        parent_titles = parent_titles[:1] + [title]
                    else:
                        parent_titles = parent_titles[:2] + [title]
                    continue
            law, section, law_title = _metadata_from_heading(title)
            if law is not None:
                active_law = law
            elif active_law is not None and section is not None:
                law = active_law
            slug = _unique_slug(title, slug_counts)
            clause_prefix = {
                "var_protocol": "var",
                "law_changes": "changes",
                "glossary": "glossary",
                "practical_guidelines": "guidelines",
                "guidelines": "guidelines",
                "about": "about",
                "quality_programme": "quality",
            }[part]
            clause = f"{clause_prefix}:{slug}"
            path = [*parent_titles, title]
            # Numbered VAR headings use the requested numeric clause form.
            if part == "var_protocol" and section is not None:
                clause = f"var:{section}"
            output.extend(
                _chunks_from_lines(
                    source="laws_book",
                    part=part,
                    status=status,
                    clause=clause,
                    base_id=f"laws_book:{part}:{slug}",
                    prefix=prefix,
                    body=content,
                    heading_path=path,
                    section_title=title,
                    settings=settings,
                    law=law,
                    law_title=law_title,
                    section=section,
                )
            )
    return output


def _prepare_circular_lines(records: Iterable[dict[str, Any]]) -> list[Line]:
    result: list[Line] = []
    for record in sorted(records, key=lambda item: int(item["page"])):
        page = int(record["page"])
        for raw in str(record.get("text", "")).splitlines():
            line = raw.strip()
            if not line or re.fullmatch(r"-{2,}", line):
                continue
            if re.match(r"^Dear\b.*\b(?:Sir|Madam)\b", line, re.I):
                continue
            if "<!--" in line or "JFAB" in line.upper():
                continue
            had_heading = bool(re.match(r"^#{1,6}\s+", line))
            segments = re.split(r"\s+(?=\d{1,2}\.\s+[A-Z])", line)
            expanded: list[str] = []
            for index, segment in enumerate(segments):
                if not segment or re.fullmatch(r"#{1,6}", segment.strip()):
                    continue
                if index and had_heading and not segment.startswith("#"):
                    segment = "## " + segment
                law_header = re.match(
                    r"^(#{1,6}\s*)?(Law\s+\d+\s*[-–]\s*.+?)\s+(\d{1,2}\.\s+[A-Z].*)$",
                    segment,
                    re.I,
                )
                if law_header:
                    marker, law_text, section_text = law_header.groups()
                    prefix = marker or ""
                    expanded.extend([f"{prefix}{law_text}", f"## {section_text}"])
                else:
                    expanded.append(segment)
            for segment in expanded:
                suffix_match = re.match(r"^(#{1,6}\s+\d{1,2}\.\s+)(.+)$", segment)
                if suffix_match:
                    title_words = suffix_match.group(2).split()
                    if len(title_words) >= 4 and title_words[-2][:1].isupper() and title_words[-1].islower():
                        main_title = " ".join(title_words[:-2])
                        suffix_title = " ".join(title_words[-2:])
                        segment = f"{suffix_match.group(1)}{main_title}\n## {suffix_title}"
                result.extend(Line(part, page) for part in segment.splitlines())
    return result


def _split_circular33_items(lines: list[Line]) -> list[tuple[int, Line, list[Line]]]:
    items: list[tuple[int, Line, list[Line]]] = []
    preamble: list[Line] = []
    current_number: int | None = None
    current_heading: Line | None = None
    current_body: list[Line] = []
    for line in lines:
        match = HEADING_RE.match(line.text.strip())
        numbered = NUMBERED_RE.match(match.group(2)) if match else None
        if numbered and int(numbered.group(1)) in {1, 2} and len(numbered.group(2).split()) >= 5:
            if current_number is not None and current_heading is not None:
                items.append((current_number, current_heading, current_body))
            current_number = int(numbered.group(1))
            current_heading = line
            current_body = _filter_circular33_intro(preamble) if current_number == 1 else []
            preamble = []
        elif current_number is None:
            preamble.append(line)
        else:
            current_body.append(line)
    if current_number is not None and current_heading is not None:
        items.append((current_number, current_heading, current_body))
    return items


def _filter_circular33_intro(lines: list[Line]) -> list[Line]:
    result: list[Line] = []
    for line in lines:
        text = line.text.strip()
        heading = HEADING_RE.match(text)
        if heading:
            title = heading.group(2).strip()
            if LAW_BLOCK_RE.match(text) or NUMBERED_RE.match(title):
                result.append(line)
            continue
        numbered = NUMBERED_RE.match(text)
        if numbered and len(numbered.group(2).split()) >= 5:
            continue
        result.append(line)
    return result


def chunk_circular33(
    records: Iterable[dict[str, Any]],
    settings: ChunkSettings,
) -> list[dict[str, Any]]:
    lines = _prepare_circular_lines(records)
    items = _split_circular33_items(lines)
    output: list[dict[str, Any]] = []
    for number, item_heading, body in items:
        item_clause = f"item_{number}"
        law_starts: list[tuple[int, Line, int | None, str | None]] = []
        for index, line in enumerate(body):
            match = LAW_BLOCK_RE.match(line.text.strip())
            if match:
                law_starts.append((index, line, int(match.group(1)), match.group(2).strip()))
        if not law_starts:
            output.extend(
                _chunks_from_lines(
                    source="circular_33",
                    part="circular",
                    status="amendment",
                    clause=item_clause,
                    base_id=f"circular_33:{item_clause}",
                    prefix=[item_heading],
                    body=body,
                    heading_path=["Circular 33", _title(item_heading.text)],
                    section_title=_title(item_heading.text),
                    settings=settings,
                )
            )
            continue

        law_groups: list[list[tuple[int, Line, int | None, str | None]]] = []
        for law_start in law_starts:
            if (
                law_groups
                and law_groups[-1][-1][2:] == law_start[2:]
            ):
                law_groups[-1].append(law_start)
            else:
                law_groups.append([law_start])

        intro = _filter_circular33_intro(body[:law_starts[0][0]])
        item_chunks: list[dict[str, Any]] = []
        for position, group in enumerate(law_groups):
            law_line = group[0][1]
            law = group[0][2]
            law_title = group[0][3]
            block: list[Line] = []
            for group_index, (start, _line, _law, _law_title) in enumerate(group):
                next_start_index = (
                    group_index + 1
                    if group_index + 1 < len(group)
                    else None
                )
                if next_start_index is not None:
                    stop = group[next_start_index][0]
                else:
                    law_position = law_starts.index(group[-1])
                    stop = (
                        law_starts[law_position + 1][0]
                        if law_position + 1 < len(law_starts)
                        else len(body)
                    )
                block.extend(body[start + 1:stop])
            if position == 0:
                block = intro + block
            section_line = next(
                (line for line in block if (match := HEADING_RE.match(line.text.strip())) and NUMBERED_RE.match(match.group(2))),
                None,
            )
            section = None
            section_title = law_title or _title(law_line.text)
            if section_line:
                section_match = NUMBERED_RE.match(HEADING_RE.match(section_line.text.strip()).group(2))
                section = int(section_match.group(1))
                section_title = section_match.group(2).strip()
            item_chunks.extend(
                _chunks_from_lines(
                    source="circular_33",
                    part="circular",
                    status="amendment",
                    clause=item_clause,
                    base_id=f"circular_33:{item_clause}:law{law}",
                    prefix=[item_heading, law_line],
                    body=block,
                    heading_path=[
                        "Circular 33",
                        _title(item_heading.text),
                        f"Law {law} ({law_title})",
                    ],
                    section_title=section_title,
                    settings=settings,
                    law=law,
                    law_title=law_title,
                    section=section,
                )
            )
        for index, chunk in enumerate(item_chunks, start=1):
            chunk["id"] = f"circular_33:{item_clause}:p{index}"
            chunk["part_index"] = index
            chunk["n_parts"] = len(item_chunks)
        output.extend(item_chunks)
    return output


def chunk_circular34(
    records: Iterable[dict[str, Any]],
    settings: ChunkSettings,
    supersedes: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    lines = _prepare_circular_lines(records)
    phase = ""
    sections: list[tuple[str, str, Line, list[Line]]] = []
    current: tuple[str, str, Line, list[Line]] | None = None
    for line in lines:
        heading = HEADING_RE.match(line.text.strip())
        if heading:
            title = heading.group(2).strip()
            if re.match(r"I{1,2}\.\s+", title):
                phase = "clarification" if title.startswith("I.") else "trial"
                continue
            numbered = NUMBERED_RE.match(title)
            if numbered and phase:
                if current is not None:
                    sections.append(current)
                num = int(numbered.group(1))
                section_title = numbered.group(2).strip()
                clause = f"{phase}_{num}"
                current = (phase, clause, line, [])
                continue
        if current is not None:
            current[3].append(line)
    if current is not None:
        sections.append(current)

    targets = supersedes or {}
    output: list[dict[str, Any]] = []
    for status, clause, root, body in sections:
        law: int | None = None
        section: int | None = None
        for target in targets.get("circular_34", {}).get(clause, []):
            if "law" in target:
                law = int(target["law"])
                section = int(target["section"]) if "section" in target else None
                break
        title = _title(root.text)
        output.extend(
            _chunks_from_lines(
                source="circular_34",
                part="circular",
                status=status,
                clause=clause,
                base_id=f"circular_34:{clause}",
                prefix=[root],
                body=body,
                heading_path=["Circular 34", title],
                section_title=title,
                settings=settings,
                law=law,
                section=section,
            )
        )
    return output
