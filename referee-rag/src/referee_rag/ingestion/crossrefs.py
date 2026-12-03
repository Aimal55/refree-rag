"""Extract and persist explicit Law and protocol cross-references."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from ..retrieval.expand import resolve_cross_reference
from ..schemas import Chunk

ROOT = Path(__file__).resolve().parents[3]
CHUNKS_PATH = ROOT / "data" / "processed" / "chunks" / "all_custom.jsonl"
DATABASE_PATH = ROOT / "data" / "processed" / "crossrefs.db"

LAW_REFERENCE = re.compile(
    r"\bLaws?\s+(\d{1,2}(?:\.\d{1,2})?(?:(?:\s*,\s*|\s+and\s+)"
    r"\d{1,2}(?:\.\d{1,2})?)*)",
    re.IGNORECASE,
)
NUMBERED_REFERENCE = re.compile(r"\d{1,2}(?:\.\d{1,2})?")


def _protocol_aliases(chunk: dict[str, Any]) -> set[str]:
    title = str(chunk.get("section_title") or "").strip(" '\"")
    clause = str(chunk.get("clause") or "").removeprefix("notes:")
    aliases = {title} if len(title) >= 8 else set()
    slug_aliases = {
        "time_limited_substitution_protocol": ("time-limited substitution protocol",),
        "off_field_treatment_assessment_protocol": ("off-field treatment protocol",),
        "throw_in_goal_kick_countdown_protocol": ("throw-in and goal-kick countdown protocol",),
        "only_the_captain_guidelines": ("'only the captain' guidelines",),
        "guidelines_for_temporary_dismissals_sin_bins": ("temporary dismissals", "sin bins"),
        "guidelines_for_return_substitutes": ("return substitutes",),
        "additional_permanent_concussion_substitutions_protocol": (
            "concussion substitutions protocol",
        ),
    }
    aliases.update(slug_aliases.get(clause, ()))
    return {alias for alias in aliases if len(alias) >= 8}


def extract_cross_references(
    chunks: list[dict[str, Any]],
) -> list[dict[str, str | None]]:
    """Return explicit references, storing only the matched reference phrase."""

    protocols: dict[str, dict[str, Any]] = {}
    for chunk in chunks:
        if chunk.get("status") not in {"protocol", "var_protocol"}:
            continue
        key = str(chunk.get("clause") or "")
        protocols.setdefault(key, chunk)

    edges: list[dict[str, str | None]] = []
    seen: set[tuple[str, str, str | None, str | None, str | None, str]] = set()
    for chunk in chunks:
        source_id = str(chunk.get("id") or "")
        text = str(chunk.get("text") or "")
        for match in LAW_REFERENCE.finditer(text):
            raw = match.group(0)
            numbers = NUMBERED_REFERENCE.findall(match.group(1))
            for number in numbers:
                law, separator, section = number.partition(".")
                edge = {
                    "source_chunk_id": source_id,
                    "target_kind": "clause" if separator else "law",
                    "target_law": law,
                    "target_clause": f"{law}.{section}" if separator else None,
                    "target_protocol": None,
                    "raw_reference": raw,
                }
                key = (
                    source_id, edge["target_kind"], edge["target_law"],
                    edge["target_clause"], None, raw,
                )
                if key not in seen:
                    edges.append(edge)
                    seen.add(key)

        folded_text = text.casefold()
        for protocol_key, protocol in protocols.items():
            if str(chunk.get("clause") or "") == protocol_key:
                continue
            for alias in sorted(_protocol_aliases(protocol), key=len, reverse=True):
                position = folded_text.find(alias.casefold())
                if position < 0:
                    continue
                raw = text[position : position + len(alias)]
                edge = {
                    "source_chunk_id": source_id,
                    "target_kind": "protocol",
                    "target_law": None,
                    "target_clause": None,
                    "target_protocol": protocol_key,
                    "raw_reference": raw,
                }
                key = (source_id, "protocol", None, None, protocol_key, raw.casefold())
                if key not in seen:
                    edges.append(edge)
                    seen.add(key)
                break
    return edges


def write_crossrefs_database(path: Path, chunks: list[dict[str, Any]]) -> int:
    """Create or refresh the reference database from chunk metadata and text."""

    path.parent.mkdir(parents=True, exist_ok=True)
    edges = extract_cross_references(chunks)
    with sqlite3.connect(path) as connection:
        connection.execute("DROP TABLE IF EXISTS cross_refs")
        connection.execute(
            """CREATE TABLE cross_refs (
                source_chunk_id TEXT NOT NULL,
                target_kind TEXT NOT NULL,
                target_law TEXT,
                target_clause TEXT,
                target_protocol TEXT,
                raw_reference TEXT NOT NULL
            )"""
        )
        connection.executemany(
            """INSERT INTO cross_refs (
                source_chunk_id, target_kind, target_law, target_clause,
                target_protocol, raw_reference
            ) VALUES (
                :source_chunk_id, :target_kind, :target_law, :target_clause,
                :target_protocol, :raw_reference
            )""",
            edges,
        )
        connection.execute(
            "CREATE INDEX cross_refs_source_idx ON cross_refs(source_chunk_id)"
        )
        connection.commit()
        return int(connection.execute("SELECT COUNT(*) FROM cross_refs").fetchone()[0])


def read_crossrefs(path: Path) -> list[dict[str, str | None]]:
    """Read persisted edges as plain dictionaries."""

    with sqlite3.connect(path) as connection:
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute(
            "SELECT * FROM cross_refs ORDER BY source_chunk_id, raw_reference"
        )]


def _read_chunks(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build or inspect explicit cross-reference edges.")
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    if args.build:
        count = write_crossrefs_database(DATABASE_PATH, _read_chunks(CHUNKS_PATH))
    elif not DATABASE_PATH.exists():
        count = write_crossrefs_database(DATABASE_PATH, _read_chunks(CHUNKS_PATH))
    else:
        with sqlite3.connect(DATABASE_PATH) as connection:
            exists = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cross_refs'"
            ).fetchone()
            count = (
                int(connection.execute("SELECT COUNT(*) FROM cross_refs").fetchone()[0])
                if exists
                else 0
            )
        if count == 0:
            count = write_crossrefs_database(DATABASE_PATH, _read_chunks(CHUNKS_PATH))

    rows = read_crossrefs(DATABASE_PATH)
    chunks = [
        Chunk(
            id=str(row["id"]),
            source=str(row.get("source") or ""),
            law=str(row.get("law") or ""),
            clause=str(row.get("clause") or ""),
            status=str(row.get("status") or ""),
            text="",
        )
        for row in _read_chunks(CHUNKS_PATH)
    ]
    print(f"crossrefs_db={DATABASE_PATH}")
    print(f"crossref_rows={count}")
    for edge in rows[:5]:
        target = resolve_cross_reference(edge, chunks)
        target_id = target.id if target is not None else "unresolved"
        print(
            f"source_id={edge['source_chunk_id']} target_id={target_id} "
            f"raw_reference={edge['raw_reference']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
