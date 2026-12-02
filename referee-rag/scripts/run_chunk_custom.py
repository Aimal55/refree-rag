from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from referee_rag.ingestion.chunk_custom import (
    ChunkSettings,
    WORD_RE,
    _collect_source,
    _event_maps,
    chunk_all_laws,
)
from referee_rag.ingestion.clean import EXPECTED_HEADING_COUNTS
from referee_rag.ingestion.headings import detect_headings

ROOT = Path(__file__).resolve().parents[1]
CLEAN_PATH = ROOT / "data" / "processed" / "clean" / "laws_book.jsonl"
CHUNK_PATH = ROOT / "data" / "processed" / "chunks" / "laws_custom.jsonl"
GOLDEN_PATH = ROOT / "eval" / "golden_set.jsonl"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_settings() -> ChunkSettings:
    config = yaml.safe_load((ROOT / "configs" / "ingestion.yaml").read_text(encoding="utf-8"))
    return ChunkSettings(
        max_tokens=int(config["max_tokens"]),
        hard_max_tokens=int(config["hard_max_tokens"]),
        min_tokens=int(config["min_tokens"]),
        chunking_strategy=str(config["chunking_strategy"]),
        chunking_version=str(config["chunking_version"]),
    )


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def validate(chunks: list[dict[str, Any]], records: list[dict[str, Any]], settings: ChunkSettings) -> list[str]:
    errors: list[str] = []
    ids = [str(chunk["id"]) for chunk in chunks]
    duplicate_ids = len(ids) - len(set(ids))
    empty_text = sum(not str(chunk.get("text", "")).strip() for chunk in chunks)
    over_hard_max = sum(
        int(chunk["token_count"]) > settings.hard_max_tokens for chunk in chunks
    )
    marker_hits = sum(
        "Laws of the Game 2026/27 |" in str(chunk["text"]) or "<!--" in str(chunk["text"])
        for chunk in chunks
    )
    if duplicate_ids:
        errors.append("duplicate chunk ids")
    for chunk in chunks:
        if not str(chunk.get("text", "")).strip():
            errors.append(f"empty text: {chunk.get('id')}")
        if int(chunk["token_count"]) > settings.hard_max_tokens:
            errors.append(f"over hard_max_tokens: {chunk.get('id')}={chunk['token_count']}")
        text = str(chunk["text"])
        if "Laws of the Game 2026/27 |" in text or "<!--" in text:
            errors.append(f"forbidden marker in {chunk.get('id')}")

    section_counts: list[str] = []
    for law, expected in EXPECTED_HEADING_COUNTS.items():
        law_chunks = [chunk for chunk in chunks if int(chunk["law"]) == law]
        found = {int(chunk["section"]) for chunk in law_chunks if int(chunk["section"]) > 0}
        section_counts.append(f"L{law}:{len(found)}/{expected}")
        missing = sorted(set(range(1, expected + 1)) - found)
        if missing:
            errors.append(f"Law {law}: missing clauses {missing}")

        detected = detect_headings(records, law)
        event_map, title_positions = _event_maps(detected)
        _, source_words = _collect_source(records, event_map, title_positions, law)
        chunk_words = sum(
            len(WORD_RE.findall(str(chunk["text"])))
            for chunk in law_chunks
        )
        ratio = chunk_words / source_words if source_words else 0.0
        print(f"text_loss L{law}: {chunk_words}/{source_words}={ratio:.4f}")
        if ratio < 0.98:
            errors.append(f"Law {law}: text-loss ratio {ratio:.4f} below 0.98")
    print("sections_found=" + ", ".join(section_counts))
    print(
        f"unique_ids={'PASS' if not duplicate_ids else 'FAIL'} duplicate_count={duplicate_ids}"
    )
    print(f"nonempty_text={'PASS' if not empty_text else 'FAIL'} empty_count={empty_text}")
    print(
        f"hard_max={'PASS' if not over_hard_max else 'FAIL'} "
        f"over_limit_count={over_hard_max} limit={settings.hard_max_tokens}"
    )
    print(f"forbidden_markers={'PASS' if not marker_hits else 'FAIL'} hits={marker_hits}")
    return errors


def check_golden(chunks: list[dict[str, Any]]) -> tuple[str, list[str]]:
    if not GOLDEN_PATH.exists():
        return "missing eval/golden_set.jsonl", []
    golden = read_jsonl(GOLDEN_PATH)
    unresolved: list[str] = []
    for item in golden:
        for citation in item.get("expected_citations", []):
            source = citation.get("source")
            law = citation.get("law")
            clause = citation.get("clause")
            if source != "laws_book" or not str(law).isdigit():
                continue
            if not any(
                chunk["source"] == source
                and str(chunk["law"]) == str(law)
                and str(chunk["clause"]) == str(clause)
                for chunk in chunks
            ):
                unresolved.append(f"source={source} law={law} clause={clause}")
    return f"loaded {len(golden)} items", unresolved


def print_inspection(chunks: list[dict[str, Any]]) -> None:
    token_counts = sorted(int(chunk["token_count"]) for chunk in chunks)
    median = (
        (token_counts[(len(token_counts) - 1) // 2] + token_counts[len(token_counts) // 2]) / 2
        if token_counts
        else 0
    )
    p95 = token_counts[max(0, math.ceil(len(token_counts) * 0.95) - 1)] if token_counts else 0
    print(f"\nchunks_total={len(chunks)} median_tokens={median:g} p95_tokens={p95}")
    print(
        "chunks_per_law="
        + ", ".join(
            f"L{law}:{sum(1 for chunk in chunks if int(chunk['law']) == law)}"
            for law in range(1, 18)
        )
    )

    ordered = sorted(chunks, key=lambda chunk: int(chunk["token_count"]))
    print("\nFIVE_LONGEST")
    for chunk in reversed(ordered[-5:]):
        print(f"{chunk['clause']}\t{chunk['token_count']}\t{str(chunk['text']).replace(chr(10), ' ')[:80]}")
    print("\nFIVE_SHORTEST")
    for chunk in ordered[:5]:
        print(f"{chunk['clause']}\t{chunk['token_count']}\t{str(chunk['text']).replace(chr(10), ' ')[:80]}")

    law11 = [chunk for chunk in chunks if chunk["law"] == 11 and chunk["section"] == 2]
    law11_text = "\n\n--- part ---\n\n".join(str(chunk["text"]) for chunk in law11)
    law11_lines = law11_text.splitlines()
    print("\nLAW_11_SECTION_2 (max 30 lines)")
    print("\n".join(law11_lines[:30]))
    if len(law11_lines) > 30:
        print("[truncated after 30 lines]")

    print("\nLAW_12_SECTION_4_PARTS")
    for chunk in chunks:
        if chunk["law"] == 12 and chunk["section"] == 4:
            preview = str(chunk["text"]).replace("\n", " ")[:80]
            print(f"{chunk['clause']}\tp{chunk['part_index']}/{chunk['n_parts']}\t{chunk['token_count']}\t{preview}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Chunk Laws 1-17.")
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Skip document-text excerpts while printing chunk validation results.",
    )
    args = parser.parse_args()
    if not CLEAN_PATH.exists():
        raise FileNotFoundError(f"Cleaned input is missing: {CLEAN_PATH}")
    records = read_jsonl(CLEAN_PATH)
    settings = load_settings()
    chunks = chunk_all_laws(records, settings)
    write_jsonl(CHUNK_PATH, chunks)

    print(f"chunks_written={CHUNK_PATH}")
    errors = validate(chunks, records, settings)
    golden_status, unresolved = check_golden(chunks)
    print(f"\ngolden_set_status={golden_status}")
    if GOLDEN_PATH.exists():
        print("unresolved_golden_citations=" + (str(unresolved) if unresolved else "none"))
    else:
        print("unresolved_golden_citations=NOT CHECKED")
    if args.summary_only:
        print(f"chunks_total={len(chunks)}")
    else:
        print_inspection(chunks)

    if errors:
        print("\nVALIDATION_ERRORS")
        for error in errors:
            print(f"- {error}")
        return 1
    if not GOLDEN_PATH.exists():
        print("\nCHUNK_VALIDATION=PASS (golden citation check is blocked by missing input)")
        print("\nVALIDATION_BLOCKED: golden citation check was not run; required file is absent.")
        return 2
    if unresolved:
        print("\nVALIDATION_ERRORS: unresolved golden citations found.")
        return 1
    print("\nVALIDATION=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
