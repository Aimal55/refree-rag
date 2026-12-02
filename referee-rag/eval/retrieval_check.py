from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from referee_rag.retrieval.local_dense import (  # noqa: E402
    load_config,
    open_local_client,
    read_jsonl,
    search,
)
from eval.id_map import resolve_citations  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "ingestion.yaml"
GOLDEN_PATH = ROOT / "eval" / "golden_set.jsonl"
CHUNKS_PATH = ROOT / "data" / "processed" / "chunks" / "all_custom.jsonl"
OUTPUT_DIR = ROOT / "eval" / "results" / "retrieval_custom_dense"
MANUAL_CHECKS = (
    {
        "query": "offside position",
        "source": "laws_book",
        "clause": "11.1",
    },
    {
        "query": "goalkeeper holding the ball too long",
        "source": "laws_book",
        "clause": "12.3",
    },
    {
        "query": "player covering mouth when speaking to an opponent",
        "source": "circular_33",
        "clause": "item_1",
    },
    {
        "query": "how many substitutes are allowed",
        "source": "laws_book",
        "clause": "3.2",
    },
    {
        "query": "what is the capital of France",
        "max_top_score": 0.6,
    },
)


def citation_targets(
    item: dict[str, Any],
    chunks: list[dict[str, Any]],
) -> tuple[set[str], list[dict[str, Any]]]:
    resolved, unresolved = resolve_citations([item], chunks)
    ids = {chunk_id for record in resolved for chunk_id in record["chunk_ids"]}
    return ids, unresolved


def metric_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [row for row in rows if row["answerable"]]
    if not answerable:
        return {"count": 0, "hit_at_5": None, "mrr": None}
    return {
        "count": len(answerable),
        "hit_at_5": sum(row["hit_at_5"] for row in answerable) / len(answerable),
        "mrr": sum(row["reciprocal_rank"] for row in answerable) / len(answerable),
    }


def grouped_metrics(
    rows: list[dict[str, Any]],
    field: str,
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(field) or "unknown")].append(row)
    return {name: metric_row(group) for name, group in sorted(groups.items())}


def print_metrics(split: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = {
        "overall": metric_row(rows),
        "by_difficulty": grouped_metrics(rows, "difficulty"),
        "by_category": grouped_metrics(rows, "category"),
    }
    overall = metrics["overall"]
    print(
        f"split={split} overall n={overall['count']} "
        f"Hit@5={overall['hit_at_5']} MRR={overall['mrr']}"
    )
    for grouping in ("by_difficulty", "by_category"):
        for name, values in metrics[grouping].items():
            print(
                f"split={split} {grouping.removeprefix('by_')}={name} "
                f"n={values['count']} Hit@5={values['hit_at_5']} "
                f"MRR={values['mrr']}"
            )
    return metrics


def clipped_text(result: dict[str, Any], limit: int) -> str:
    return " ".join(str(result["payload"].get("text", "")).split())[:limit]


def question_terms(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def expected_ranks(
    expected_ids: set[str],
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_id = {result["id"]: (rank, result["score"]) for rank, result in enumerate(results, 1)}
    return [
        {
            "id": chunk_id,
            "rank": by_id[chunk_id][0] if chunk_id in by_id else None,
            "score": by_id[chunk_id][1] if chunk_id in by_id else None,
        }
        for chunk_id in sorted(expected_ids)
    ]


def current_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def diagnose_failure(
    question: str,
    expected_ids: set[str],
    expected_chunks: dict[str, dict[str, Any]],
    results: list[dict[str, Any]],
    unresolved: list[dict[str, Any]],
    expected_sources: set[str],
) -> dict[str, Any]:
    ranks = expected_ranks(expected_ids, results)
    top_three = results[:3]
    top_three_sources = {str(result["source"]) for result in top_three}
    evidence: dict[str, Any] = {
        "expected_chunk_ranks": ranks,
        "top_three": [
            {
                "source": result["source"],
                "clause": result["clause"],
                "score": result["score"],
            }
            for result in top_three
        ],
    }

    if unresolved or (expected_sources and not expected_ids):
        return {
            "cause": "unresolved clause",
            "evidence": {**evidence, "unresolved": unresolved},
        }
    if not expected_ids:
        return {"cause": "other", "evidence": evidence}
    if expected_sources and top_three_sources and expected_sources.isdisjoint(top_three_sources):
        return {"cause": "wrong source", "evidence": evidence}

    query = question_terms(question)
    for rank in ranks:
        if rank["rank"] is None or not 6 <= rank["rank"] <= 20:
            continue
        chunk = expected_chunks[rank["id"]]
        heading = " ".join(str(part) for part in chunk.get("heading_path", []))
        heading_terms = question_terms(heading)
        overlap = len(query & heading_terms) / len(query) if query else 0.0
        evidence["vocabulary_comparison"] = {
            "ranked_chunk": rank["id"],
            "rank": rank["rank"],
            "heading_path": chunk.get("heading_path", []),
            "question_term_overlap": round(overlap, 3),
        }
        if overlap < 0.35:
            return {"cause": "vocabulary mismatch", "evidence": evidence}

    by_clause: dict[str, list[str]] = defaultdict(list)
    for chunk_id in expected_ids:
        chunk = expected_chunks.get(chunk_id)
        if chunk:
            by_clause[str(chunk.get("clause", ""))].append(chunk_id)
    for clause, chunk_ids in by_clause.items():
        if len(chunk_ids) < 2:
            continue
        found_terms = {
            chunk_id: query & question_terms(str(expected_chunks[chunk_id].get("text", "")))
            for chunk_id in chunk_ids
        }
        distributed = set().union(*found_terms.values()) if found_terms else set()
        largest_single = max((len(terms) for terms in found_terms.values()), default=0)
        if len(distributed) > largest_single:
            evidence["chunk_boundary"] = {
                "clause": clause,
                "part_question_terms": {
                    chunk_id: sorted(terms) for chunk_id, terms in found_terms.items()
                },
            }
            return {"cause": "chunk boundary", "evidence": evidence}

    return {"cause": "other", "evidence": evidence}


def main() -> int:
    for required in (GOLDEN_PATH, CHUNKS_PATH):
        if not required.exists():
            raise FileNotFoundError(
                f"Required input is missing: {required}. "
                "The evaluator reads only eval/golden_set.jsonl; it never falls back."
            )

    config = load_config(CONFIG_PATH)
    commit = current_commit()
    chunking_version = str(config["chunking_version"])
    chunks = read_jsonl(CHUNKS_PATH)
    indexed_ids = {
        str(chunk["id"])
        for chunk in chunks
        if chunk.get("index_by_default") is True
    }
    golden_items = read_jsonl(GOLDEN_PATH)
    if not golden_items:
        raise ValueError(f"Golden set has no items: {GOLDEN_PATH}")

    model = TextEmbedding(
        model_name=str(config["embedding_model"]),
        cache_dir=str(ROOT / str(config["embedding_cache_path"])),
    )
    client = open_local_client(ROOT / str(config["qdrant_local_path"]))
    try:
        collection = str(config["qdrant_collection"])
        if not client.collection_exists(collection):
            raise RuntimeError(f"Qdrant collection does not exist: {collection}")

        chunks_by_id = {str(chunk["id"]): chunk for chunk in chunks}
        print("MANUAL_CHECKS")
        manual_rows: list[dict[str, Any]] = []
        for check in MANUAL_CHECKS:
            query = str(check["query"])
            results = search(client, collection, model, query, limit=20)
            expected_ids = {
                str(chunk["id"])
                for chunk in chunks
                if chunk.get("source") == check.get("source")
                and chunk.get("clause") == check.get("clause")
            } if "clause" in check else set()
            if "max_top_score" in check:
                passed = bool(results) and results[0]["score"] < float(check["max_top_score"])
                expected_label = f"top_score<{check['max_top_score']}"
            else:
                passed = any(
                    result["source"] == check["source"]
                    and result["clause"] == check["clause"]
                    for result in results[:3]
                )
                expected_label = f"{check['source']}:{check['clause']}"
            top_three = [
                {
                    "source": result["source"],
                    "clause": result["clause"],
                    "score": result["score"],
                }
                for result in results[:3]
            ]
            manual_row = {
                "query": query,
                "expected": expected_label,
                "expected_chunk_ids": sorted(expected_ids),
                "passed": passed,
                "top_score": results[0]["score"] if results else None,
                "expected_sources": [str(check["source"])] if check.get("source") else [],
                "top_results": results,
                "top_three": top_three,
            }
            manual_rows.append(manual_row)
            print(
                f"{'PASS' if passed else 'FAIL'} query={query!r} "
                f"expected={expected_label} top3="
                f"{[(row['source'], row['clause'], round(row['score'], 4)) for row in top_three]}"
            )
            for result in results[:3]:
                print(
                    f"  preview={clipped_text(result, 100)!r}"
                )

        manual_failures: list[dict[str, Any]] = []
        for row in manual_rows:
            if row["passed"]:
                continue
            expected_sources = set(row["expected_sources"])
            diagnosis = diagnose_failure(
                row["query"],
                set(row["expected_chunk_ids"]),
                chunks_by_id,
                row["top_results"],
                [],
                expected_sources,
            )
            failure = {**row, "diagnosis": diagnosis}
            manual_failures.append(failure)
            print(f"MANUAL_FAILURE query={row['query']!r}")
            print(f"  expected_chunk_ids={row['expected_chunk_ids'] or 'none'}")
            for rank in diagnosis["evidence"]["expected_chunk_ranks"]:
                print(
                    f"  expected id={rank['id']} rank={rank['rank'] or 'not in top 20'} "
                    f"score={rank['score']}"
                )
            print(
                "  top3="
                + str(
                    [
                        (result["source"], result["clause"], round(result["score"], 4))
                        for result in row["top_results"][:3]
                    ]
                )
            )
            print(f"  likely_cause={diagnosis['cause']} evidence={diagnosis['evidence']}")

        rows: list[dict[str, Any]] = []
        unresolved_records: list[dict[str, Any]] = []
        unresolved_by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in golden_items:
            expected_ids, unresolved = citation_targets(item, chunks)
            unresolved_records.extend(unresolved)
            unresolved_by_item[str(item.get("id"))].extend(unresolved)
            expected_indexed_ids = expected_ids.intersection(indexed_ids)
            results = search(
                client,
                collection,
                model,
                str(item["question"]),
                limit=20,
            )
            matching_rank = next(
                (
                    rank
                    for rank, result in enumerate(results, start=1)
                    if result["id"] in expected_indexed_ids
                    and rank <= 5
                ),
                None,
            )
            answerable = bool(item.get("answerable", True))
            rows.append(
                {
                    "id": item.get("id"),
                    "question": item["question"],
                    "split": str(item.get("split", "unknown")),
                    "difficulty": item.get("difficulty"),
                    "category": item.get("category"),
                    "answerable": answerable,
                    "embedding_model": str(config["embedding_model"]),
                    "chunking_version": chunking_version,
                    "git_commit": commit,
                    "expected_clauses": [
                        f"{citation.get('source')}:{citation.get('clause')}"
                        for citation in item.get("expected_citations", [])
                    ],
                    "citations": item.get("expected_citations", []),
                    "expected_chunk_ids": sorted(expected_ids),
                    "expected_indexed_chunk_ids": sorted(expected_indexed_ids),
                    "hit_at_5": bool(matching_rank) if answerable else None,
                    "reciprocal_rank": 1 / matching_rank if matching_rank else 0.0,
                    "top_score": results[0]["score"] if results else None,
                    "top_results": [
                        {
                            "id": result["id"],
                            "source": result["source"],
                            "clause": result["clause"],
                            "law": result["payload"].get("law"),
                            "score": result["score"],
                        }
                        for result in results
                    ],
                }
            )
    finally:
        client.close()

    split_names = sorted({row["split"] for row in rows} | {"dev", "test"})
    split_metrics: dict[str, Any] = {}
    for split in split_names:
        split_rows = [row for row in rows if row["split"] == split]
        split_metrics[split] = print_metrics(split, split_rows)

    print("FAILED_DEV_QUESTIONS")
    dev_failures = [
        row for row in rows
        if row["split"] == "dev" and row["answerable"] and not row["hit_at_5"]
    ]
    for row in dev_failures:
        diagnosis = diagnose_failure(
            str(row["question"]),
            set(row["expected_chunk_ids"]),
            chunks_by_id,
            [
                {
                    **result,
                    "payload": chunks_by_id.get(result["id"], {}),
                }
                for result in row["top_results"]
            ],
            unresolved_by_item[str(row["id"])],
            {str(citation.get("source", "")) for citation in row["citations"]},
        )
        row["failure_diagnosis"] = diagnosis
        print(
            f"id={row['id']} question={row['question']!r} "
            f"expected_clauses={row['expected_clauses']}"
        )
        print(f"  expected_chunk_ids={row['expected_chunk_ids'] or 'none'}")
        for rank in diagnosis["evidence"]["expected_chunk_ranks"]:
            print(
                f"  expected id={rank['id']} rank={rank['rank'] or 'not in top 20'} "
                f"score={rank['score']}"
            )
        print(
            "  top3="
            + str(
                [
                    (result["source"], result["clause"], round(result["score"], 4))
                    for result in row["top_results"][:3]
                ]
            )
        )
        print(f"  likely_cause={diagnosis['cause']} evidence={diagnosis['evidence']}")
    if not dev_failures:
        print("none")

    print("UNANSWERABLE_SCORE_COMPARISON")
    score_comparisons: dict[str, Any] = {}
    for split in split_names:
        split_rows = [row for row in rows if row["split"] == split]
        answerable_scores = [
            row["top_score"]
            for row in split_rows
            if row["answerable"] and row["top_score"] is not None
        ]
        answerable_average = (
            sum(answerable_scores) / len(answerable_scores)
            if answerable_scores
            else None
        )
        comparisons = []
        for row in split_rows:
            if row["answerable"]:
                continue
            comparison = {
                "id": row["id"],
                "question": row["question"],
                "top_score": row["top_score"],
                "answerable_average_top_score": answerable_average,
            }
            comparisons.append(comparison)
            print(
                f"split={split} id={row['id']} top_score={row['top_score']} "
                f"answerable_average_top_score={answerable_average}"
            )
        score_comparisons[split] = {
            "answerable_average_top_score": answerable_average,
            "unanswerable": comparisons,
        }

    for unresolved in unresolved_records:
        print(
            f"UNRESOLVED_CITATION id={unresolved['item_id']} "
            f"source={unresolved['source']} law={unresolved['law']} "
            f"clause={unresolved['clause']} "
            f"closest={unresolved['closest_clauses']}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    per_question_path = OUTPUT_DIR / "per_question.jsonl"
    with per_question_path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "golden_set_path": str(GOLDEN_PATH.relative_to(ROOT)),
        "golden_item_count": len(golden_items),
        "embedding_model": str(config["embedding_model"]),
        "chunking_version": chunking_version,
        "git_commit": commit,
        "collection": str(config["qdrant_collection"]),
        "indexed_chunk_count": len(indexed_ids),
        "split_metrics": split_metrics,
        "unanswerable_score_comparison": score_comparisons,
        "unresolved_citation_count": len(unresolved_records),
        "dev_failure_count": len(dev_failures),
        "manual_checks": [
            {
                "query": row["query"],
                "expected": row["expected"],
                "passed": row["passed"],
                "expected_chunk_ids": row["expected_chunk_ids"],
                "top3": row["top_three"],
            }
            for row in manual_rows
        ],
        "manual_failures": [
            {
                "query": row["query"],
                "diagnosis": row["diagnosis"],
            }
            for row in manual_failures
        ],
    }
    summary_path = OUTPUT_DIR / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"golden_set={GOLDEN_PATH}")
    print(f"golden_item_count={len(golden_items)}")
    print(f"unresolved_citation_count={len(unresolved_records)}")
    print(f"summary={summary_path}")
    print(f"per_question={per_question_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
