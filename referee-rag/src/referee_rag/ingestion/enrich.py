from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import yaml


def load_supersedes(path: Path) -> dict[str, Any]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Supersedes configuration must be a mapping: {path}")
    return loaded


def _target_ids(
    target: dict[str, Any],
    chunks: list[dict[str, Any]],
) -> list[str]:
    if "protocol" in target:
        protocol = str(target["protocol"])
        if protocol == "var":
            matches = [
                chunk for chunk in chunks
                if chunk.get("source") == "laws_book"
                and chunk.get("status") == "var_protocol"
            ]
        else:
            clause = f"notes:{protocol}"
            matches = [
                chunk for chunk in chunks
                if chunk.get("source") == "laws_book" and chunk.get("clause") == clause
            ]
    else:
        law = str(target["law"])
        section = str(target["section"])
        clause = f"{law}.{section}"
        matches = [
            chunk for chunk in chunks
            if chunk.get("source") == "laws_book"
            and str(chunk.get("law")) == law
            and str(chunk.get("clause")) == clause
        ]
    return [str(chunk["id"]) for chunk in matches]


def _context(chunk: dict[str, Any]) -> str:
    source = str(chunk.get("source", ""))
    clause = str(chunk.get("clause", ""))
    if source.startswith("circular_"):
        number = source.removeprefix("circular_")
        topic = str(chunk.get("section_title") or "")
        law = chunk.get("law")
        section = chunk.get("section")
        location = f", Law {law}" if law is not None else ""
        if section is not None:
            location += f" section {section}"
        return f"Circular {number}, {clause}{location}: {topic}.".strip()
    existing = str(chunk.get("context") or "").strip()
    if existing:
        return " ".join(existing.splitlines()).strip()
    path = chunk.get("heading_path") or []
    title = str(path[-1]) if path else str(chunk.get("section_title") or clause)
    return f"{chunk.get('part', 'Book')}: {title}."


def enrich_chunks(
    chunks: Iterable[dict[str, Any]],
    supersedes: dict[str, Any],
    indexable_statuses: Iterable[str],
) -> list[dict[str, Any]]:
    source_chunks = [dict(chunk) for chunk in chunks]
    indexable = set(indexable_statuses)
    config = supersedes

    for chunk in source_chunks:
        source = str(chunk.get("source", ""))
        status = str(chunk.get("status", ""))
        clause = str(chunk.get("clause", ""))
        chunk["priority"] = 1 if source == "laws_book" else 3
        chunk["index_by_default"] = status in indexable
        chunk["context"] = _context(chunk)
        resolved: list[str] = []
        targets = config.get(source, {}).get(clause, [])
        if status != "trial":
            for target in targets:
                resolved.extend(_target_ids(target, source_chunks))
        chunk["supersedes"] = list(dict.fromkeys(resolved))
    return source_chunks
