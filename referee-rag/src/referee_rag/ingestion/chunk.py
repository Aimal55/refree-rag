"""Structure-aware chunk interfaces with a simple baseline implementation."""

import re

from ..schemas import Chunk

LAW_HEADING = re.compile(r"(?m)^#{1,3}\s*Law\s*([0-9]+(?:-[0-9]+)?)[.:]?\s*(.*)$", re.I)


def chunk_markdown(markdown: str, source: str = "") -> list[Chunk]:
    """Baseline heading-based split; tune law/section boundaries later."""

    matches = list(LAW_HEADING.finditer(markdown))
    if not matches:
        return []
    chunks: list[Chunk] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(markdown)
        text = markdown[match.start():end].strip()
        law = match.group(1)
        title = match.group(2).strip()
        chunks.append(Chunk(
            id=f"{source}:{law}:{index}",
            source=source,
            law=law,
            law_title=title,
            clause="",
            section_title="",
            text=text,
        ))
    return chunks
