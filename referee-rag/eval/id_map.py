from __future__ import annotations

import json
from difflib import get_close_matches
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT / "eval" / "golden_set.jsonl"
CHUNKS_PATH = ROOT / "data" / "processed" / "chunks" / "all_custom.jsonl"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def build_id_map(chunks: list[dict[str, Any]]) -> dict[tuple[str, str], list[str]]:
    result: dict[tuple[str, str], list[str]] = {}
    for chunk in chunks:
        key = (str(chunk.get("source", "")), str(chunk.get("clause", "")))
        result.setdefault(key, []).append(str(chunk["id"]))
    return result


def resolve_citations(
    golden_items: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    id_map = build_id_map(chunks)
    resolved: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    clauses_by_source: dict[str, set[str]] = {}
    for source, clause in id_map:
        clauses_by_source.setdefault(source, set()).add(clause)

    for item in golden_items:
        for citation in item.get("expected_citations", []):
            source = str(citation.get("source", ""))
            clause = str(citation.get("clause", ""))
            key = (source, clause)
            ids = id_map.get(key, [])
            citation_key = f"{item.get('id', '<unknown>')}:{source}:{citation.get('law')}:{clause}"
            if ids:
                resolved.append({"citation_key": citation_key, "chunk_ids": ids})
                continue
            nearest = get_close_matches(
                clause,
                sorted(clauses_by_source.get(source, set())),
                n=5,
                cutoff=0.0,
            )
            unresolved.append(
                {
                    "item_id": item.get("id"),
                    "source": source,
                    "law": citation.get("law"),
                    "clause": clause,
                    "closest_clauses": nearest,
                }
            )
    return resolved, unresolved


def main() -> int:
    if not GOLDEN_PATH.exists():
        print(f"GOLDEN_SET_BLOCKED: missing {GOLDEN_PATH}")
        return 2
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(f"Chunks file is missing: {CHUNKS_PATH}")
    golden_items = read_jsonl(GOLDEN_PATH)
    chunks = read_jsonl(CHUNKS_PATH)
    resolved, unresolved = resolve_citations(golden_items, chunks)
    expected_count = sum(len(item.get("expected_citations", [])) for item in golden_items)
    print(
        f"golden_items={len(golden_items)} expected_citations={expected_count} "
        f"resolved_citations={len(resolved)}"
    )
    for item in unresolved:
        print(
            "UNRESOLVED "
            f"id={item['item_id']} source={item['source']} law={item['law']} "
            f"clause={item['clause']} closest={item['closest_clauses']}"
        )
    print(f"unresolved_citations={len(unresolved)}")
    return 1 if unresolved else 0


if __name__ == "__main__":
    raise SystemExit(main())
