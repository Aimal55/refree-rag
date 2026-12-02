from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from eval.id_map import GOLDEN_PATH, resolve_citations
from referee_rag.ingestion.chunk_custom import ChunkSettings, estimate_tokens
from referee_rag.ingestion.chunk_task4 import (
    PROTOCOL_SLUGS,
    chunk_book_parts,
    chunk_circular33,
    chunk_circular34,
    chunk_notes,
)
from referee_rag.ingestion.enrich import enrich_chunks, load_supersedes

PROCESSED = ROOT / "data" / "processed"
CLEAN = PROCESSED / "clean"
CHUNKS_DIR = PROCESSED / "chunks"
LAWS_PATH = CHUNKS_DIR / "laws_custom.jsonl"
ALL_PATH = CHUNKS_DIR / "all_custom.jsonl"
CONFIG_PATH = ROOT / "configs" / "ingestion.yaml"
SUPERSEDES_PATH = ROOT / "configs" / "supersedes.yaml"
INDEXABLE_STATUSES = {
    "law",
    "protocol",
    "trial",
    "amendment",
    "clarification",
    "var_protocol",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_settings() -> tuple[ChunkSettings, list[str]]:
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    statuses = config.get("index_by_default")
    if not isinstance(statuses, list) or not all(isinstance(item, str) for item in statuses):
        raise ValueError("configs/ingestion.yaml must define index_by_default as a list.")
    if set(statuses) != INDEXABLE_STATUSES:
        raise ValueError(
            "index_by_default must contain exactly the configured statuses: "
            + ", ".join(sorted(INDEXABLE_STATUSES))
        )
    settings = ChunkSettings(
        max_tokens=int(config["max_tokens"]),
        hard_max_tokens=int(config["hard_max_tokens"]),
        min_tokens=int(config["min_tokens"]),
        chunking_strategy=str(config["chunking_strategy"]),
        chunking_version=str(config["chunking_version"]),
    )
    return settings, statuses


def validate(
    chunks: list[dict[str, Any]],
    settings: ChunkSettings,
) -> list[str]:
    errors: list[str] = []
    ids = [str(chunk["id"]) for chunk in chunks]
    duplicate_count = len(ids) - len(set(ids))
    empty_count = sum(not str(chunk.get("text", "")).strip() for chunk in chunks)
    hard_count = sum(int(chunk["token_count"]) > settings.hard_max_tokens for chunk in chunks)
    marker_count = sum(
        "Laws of the Game 2026/27 |" in str(chunk["text"])
        or "<!--" in str(chunk["text"])
        or "JFAB" in str(chunk["text"]).upper()
        for chunk in chunks
    )
    circular_cleanup_hits = sum(
        bool(
            re.search(
                r"(?im)^\s*(?:Dear\b.*\b(?:Sir|Madam)\b|-{2,})",
                str(chunk["text"]),
            )
        )
        for chunk in chunks
        if str(chunk["source"]).startswith("circular_")
    )
    if duplicate_count:
        errors.append(f"duplicate ids: {duplicate_count}")
    if empty_count:
        errors.append(f"empty text: {empty_count}")
    if hard_count:
        errors.append(f"chunks over hard_max_tokens: {hard_count}")
    if marker_count:
        errors.append(f"forbidden marker hits: {marker_count}")
    if circular_cleanup_hits:
        errors.append(f"unremoved circular salutation/divider lines: {circular_cleanup_hits}")
    token_count_mismatches = sum(
        int(chunk["token_count"]) != estimate_tokens(str(chunk["text"]))
        for chunk in chunks
    )
    if token_count_mismatches:
        errors.append(f"token_count mismatches: {token_count_mismatches}")
    priority_mismatches = sum(
        int(chunk["priority"]) != (1 if chunk["source"] == "laws_book" else 3)
        for chunk in chunks
    )
    if priority_mismatches:
        errors.append(f"priority mismatches: {priority_mismatches}")
    context_mismatches = sum(
        not str(chunk.get("context", "")).strip()
        or "\n" in str(chunk.get("context", ""))
        for chunk in chunks
    )
    if context_mismatches:
        errors.append(f"missing or multiline contexts: {context_mismatches}")

    known_ids = set(ids)
    unresolved_supersedes = [
        (chunk["id"], target)
        for chunk in chunks
        for target in chunk.get("supersedes", [])
        if target not in known_ids
    ]
    if unresolved_supersedes:
        errors.append(f"unresolved supersedes ids: {unresolved_supersedes}")

    print(f"unique_ids={'PASS' if not duplicate_count else 'FAIL'} duplicates={duplicate_count}")
    print(f"nonempty_text={'PASS' if not empty_count else 'FAIL'} empty={empty_count}")
    print(
        f"hard_max={'PASS' if not hard_count else 'FAIL'} "
        f"over_limit={hard_count} limit={settings.hard_max_tokens}"
    )
    print(f"forbidden_markers={'PASS' if not marker_count else 'FAIL'} hits={marker_count}")
    print(
        f"circular_cleanup={'PASS' if not circular_cleanup_hits else 'FAIL'} "
        f"hits={circular_cleanup_hits}"
    )
    print(
        f"token_counts={'PASS' if not token_count_mismatches else 'FAIL'} "
        f"mismatches={token_count_mismatches}"
    )
    print(
        f"priorities={'PASS' if not priority_mismatches else 'FAIL'} "
        f"mismatches={priority_mismatches}"
    )
    print(
        f"contexts={'PASS' if not context_mismatches else 'FAIL'} "
        f"invalid={context_mismatches}"
    )
    print(f"supersedes_targets={'PASS' if not unresolved_supersedes else 'FAIL'}")

    notes_clauses = {str(chunk["clause"]) for chunk in chunks if chunk["part"] == "notes"}
    missing_notes = sorted(f"notes:{slug}" for slug in PROTOCOL_SLUGS if f"notes:{slug}" not in notes_clauses)
    if missing_notes:
        errors.append(f"missing Notes clauses: {missing_notes}")
    notes_trials_present = "notes:ifab_trials" in notes_clauses
    if not notes_trials_present:
        errors.append(
            "notes:ifab_trials source heading was not found in the cleaned book sides 17-44"
        )
    expected_circular = {
        "circular_33": {"item_1", "item_2"},
        "circular_34": {
            "clarification_1", "clarification_2", "clarification_3",
            "trial_1", "trial_2",
        },
    }
    missing_circular: dict[str, list[str]] = {}
    for source, expected in expected_circular.items():
        found = {str(chunk["clause"]) for chunk in chunks if chunk["source"] == source}
        missing = sorted(expected - found)
        if missing:
            missing_circular[source] = missing
    if missing_circular:
        errors.append(f"missing circular clauses: {missing_circular}")
    print("notes_protocol_slugs=" + ("PASS" if not missing_notes else str(missing_notes)))
    print(f"notes_ifab_trials={'FOUND' if notes_trials_present else 'MISSING'}")
    print("circular_clauses=" + ("PASS" if not missing_circular else str(missing_circular)))

    for chunk in chunks:
        expected_default = chunk["status"] in INDEXABLE_STATUSES
        if chunk.get("index_by_default") is not expected_default:
            errors.append(f"incorrect index_by_default: {chunk['id']}")
    by_source = Counter(str(chunk["source"]) for chunk in chunks)
    by_status = Counter(str(chunk["status"]) for chunk in chunks)
    by_index = Counter(bool(chunk["index_by_default"]) for chunk in chunks)
    print("counts_by_source=" + ", ".join(f"{key}:{by_source[key]}" for key in sorted(by_source)))
    print("counts_by_status=" + ", ".join(f"{key}:{by_status[key]}" for key in sorted(by_status)))
    print(f"counts_by_index_by_default=true:{by_index[True]}, false:{by_index[False]}")
    return errors


def print_required_inspection(chunks: list[dict[str, Any]]) -> None:
    item_chunks = [
        chunk for chunk in chunks
        if chunk["source"] == "circular_33" and chunk["clause"] == "item_1"
    ]
    item_text = "\n\n--- part ---\n\n".join(str(chunk["text"]) for chunk in item_chunks)
    item_lines = item_text.splitlines()
    print("\nCIRCULAR_33_ITEM_1_FULL_TEXT (maximum 30 lines)")
    print("\n".join(item_lines[:30]))
    if len(item_lines) > 30:
        print("[truncated after 30 lines]")

    print("\nNOTES_PROTOCOL_CHUNK_PREVIEWS")
    for slug in sorted(PROTOCOL_SLUGS):
        protocol_chunks = [
            chunk for chunk in chunks
            if chunk["source"] == "laws_book" and chunk["clause"] == f"notes:{slug}"
        ]
        for chunk in protocol_chunks:
            preview = " ".join(str(chunk["text"]).splitlines()).strip()[:80]
            print(
                f"{chunk['clause']}\tp{chunk['part_index']}/{chunk['n_parts']}"
                f"\t{preview}"
            )

    token_counts = sorted(int(chunk["token_count"]) for chunk in chunks)
    median = (
        (token_counts[(len(token_counts) - 1) // 2] + token_counts[len(token_counts) // 2]) / 2
        if token_counts else 0
    )
    p95 = token_counts[max(0, math.ceil(len(token_counts) * 0.95) - 1)] if token_counts else 0
    print(f"\nchunks_total={len(chunks)} median_tokens={median:g} p95_tokens={p95}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Chunk and enrich all non-Law book parts.")
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Skip document-text excerpts while printing chunk validation results.",
    )
    args = parser.parse_args()
    for path in (LAWS_PATH, CLEAN / "laws_book.jsonl", CLEAN / "circular_33.jsonl", CLEAN / "circular_34.jsonl"):
        if not path.exists():
            raise FileNotFoundError(f"Required Task 4 input is missing: {path}")
    settings, indexable_statuses = load_settings()
    supersedes = load_supersedes(SUPERSEDES_PATH)
    laws = read_jsonl(LAWS_PATH)
    book_records = read_jsonl(CLEAN / "laws_book.jsonl")
    notes = chunk_notes(book_records, settings)
    circular_33 = chunk_circular33(read_jsonl(CLEAN / "circular_33.jsonl"), settings)
    circular_34 = chunk_circular34(
        read_jsonl(CLEAN / "circular_34.jsonl"), settings, supersedes
    )
    book_other = chunk_book_parts(book_records, settings)

    raw_chunks = [*laws, *notes, *circular_33, *circular_34, *book_other]
    enriched = enrich_chunks(raw_chunks, supersedes, indexable_statuses)
    groups = {
        "laws_custom.jsonl": [chunk for chunk in enriched if chunk["source"] == "laws_book" and chunk["part"] == "law"],
        "notes_custom.jsonl": [chunk for chunk in enriched if chunk["part"] == "notes"],
        "circular_33_custom.jsonl": [chunk for chunk in enriched if chunk["source"] == "circular_33"],
        "circular_34_custom.jsonl": [chunk for chunk in enriched if chunk["source"] == "circular_34"],
        "book_other_custom.jsonl": [
            chunk for chunk in enriched
            if chunk["source"] == "laws_book" and chunk["part"] not in {"law", "notes"}
        ],
    }
    for name, rows in groups.items():
        write_jsonl(CHUNKS_DIR / name, rows)
        print(f"chunks_written={CHUNKS_DIR / name} count={len(rows)}")
    write_jsonl(ALL_PATH, enriched)
    print(f"chunks_written={ALL_PATH} count={len(enriched)}")

    errors = validate(enriched, settings)
    if args.summary_only:
        print(f"chunks_total={len(enriched)}")
    else:
        print_required_inspection(enriched)

    if GOLDEN_PATH.exists():
        golden = read_jsonl(GOLDEN_PATH)
        resolved, unresolved = resolve_citations(golden, enriched)
        print(f"\ngolden_items={len(golden)} resolved_citations={len(resolved)}")
        for item in unresolved:
            print(
                "UNRESOLVED "
                f"id={item['item_id']} source={item['source']} law={item['law']} "
                f"clause={item['clause']} closest={item['closest_clauses']}"
            )
        print(f"unresolved_golden_citations={len(unresolved)}")
        if unresolved:
            errors.append("unresolved golden-set citations")
    else:
        print(f"\nGOLDEN_SET_BLOCKED: missing {GOLDEN_PATH}")
        print("unresolved_golden_citations=NOT CHECKED")

    if errors:
        print("\nVALIDATION_ERRORS")
        for error in errors:
            print(f"- {error}")
        return 1
    if not GOLDEN_PATH.exists():
        print("\nTASK4_VALIDATION_BLOCKED: all available checks passed; golden-set check is not run.")
        return 2
    print("\nTASK4_VALIDATION=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
