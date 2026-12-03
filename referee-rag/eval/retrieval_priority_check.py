"""Dev-only retrieval evaluation for source-priority and metadata-filter mode."""

from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from eval.id_map import resolve_citations  # noqa: E402
from referee_rag.config import load_config as load_pipeline_config  # noqa: E402
from referee_rag.retrieval.local_dense import (  # noqa: E402
    LocalDenseRetriever,
    read_jsonl,
)
from referee_rag.retrieval.local_dense import (  # noqa: E402
    load_config as load_ingestion_config,
)

GOLDEN_PATH = ROOT / "eval" / "golden_set.jsonl"
CHUNKS_PATH = ROOT / "data" / "processed" / "chunks" / "all_custom.jsonl"
INGESTION_CONFIG_PATH = ROOT / "configs" / "ingestion.yaml"
OUTPUT_DIR = ROOT / "eval" / "results" / "retrieval_source_priority_v1"


def current_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def retrieval_metrics(
    rows: list[dict[str, Any]],
    hit_field: str = "hit_at_5",
    rank_field: str = "reciprocal_rank",
) -> dict[str, Any]:
    answerable = [row for row in rows if row["answerable"]]
    if not answerable:
        return {"count": 0, "hit_rate": None, "mrr": None}
    return {
        "count": len(answerable),
        "hit_rate": sum(row[hit_field] for row in answerable) / len(answerable),
        "mrr": sum(row[rank_field] for row in answerable) / len(answerable),
    }


def grouped_metrics(
    rows: list[dict[str, Any]],
    field: str,
    hit_field: str = "hit_at_5",
    rank_field: str = "reciprocal_rank",
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(field) or "unknown")].append(row)
    return {
        name: retrieval_metrics(group, hit_field, rank_field)
        for name, group in sorted(groups.items())
    }


def main() -> int:
    for path in (GOLDEN_PATH, CHUNKS_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required input is missing: {path}")

    pipeline_config = load_pipeline_config("source_priority_v1")
    if not pipeline_config.source_priority or pipeline_config.metadata_filter:
        raise ValueError(
            "source_priority_v1 must enable supersedes injection and disable metadata filters."
        )
    ingestion_config = load_ingestion_config(INGESTION_CONFIG_PATH)
    chunks = read_jsonl(CHUNKS_PATH)
    indexed_ids = {
        str(chunk["id"])
        for chunk in chunks
        if chunk.get("index_by_default") is True
    }
    dev_items = [
        item
        for item in read_jsonl(GOLDEN_PATH)
        if str(item.get("split", "unknown")) == "dev"
    ]
    if not dev_items:
        raise ValueError("No dev items found in eval/golden_set.jsonl.")

    unresolved: list[dict[str, Any]] = []
    prepared_items: list[dict[str, Any]] = []
    for item in dev_items:
        resolved, missing = resolve_citations([item], chunks)
        unresolved.extend(missing)
        expected_ids = {
            str(chunk_id)
            for record in resolved
            for chunk_id in record["chunk_ids"]
        }
        prepared_items.append(
            {
                "item": item,
                "expected_ids": expected_ids,
                "expected_indexed_ids": expected_ids.intersection(indexed_ids),
            }
        )

    mode_rows: dict[str, list[dict[str, Any]]] = {}
    for mode, source_priority in (
        ("baseline", False),
        ("source_priority_v1", True),
    ):
        rows: list[dict[str, Any]] = []
        retriever = LocalDenseRetriever(
            ROOT,
            INGESTION_CONFIG_PATH,
            source_priority=source_priority,
        )
        try:
            for prepared in prepared_items:
                item = prepared["item"]
                expected_ids = prepared["expected_ids"]
                expected_indexed_ids = prepared["expected_indexed_ids"]
                top_chunks, context_chunks = retriever.retrieve_with_context(
                    str(item["question"]),
                    pipeline_config.top_k,
                )
                top_rank, top_id = _best_expected_rank(top_chunks, expected_indexed_ids)
                context_rank, context_id = _best_expected_rank(
                    context_chunks, expected_indexed_ids
                )
                answerable = bool(item.get("answerable", True))
                rows.append(
                    {
                        "id": item.get("id"),
                        "split": "dev",
                        "difficulty": item.get("difficulty"),
                        "category": item.get("category"),
                        "answerable": answerable,
                        "question": item["question"],
                        "expected_chunk_ids": sorted(expected_ids),
                        "expected_indexed_chunk_ids": sorted(expected_indexed_ids),
                        "expected_top5_rank": top_rank,
                        "best_top5_expected_chunk_id": top_id,
                        "hit_at_5": bool(top_rank) if answerable else None,
                        "reciprocal_rank": (
                            1 / top_rank if answerable and top_rank else 0.0
                        ),
                        "context_expected_rank": context_rank,
                        "best_context_expected_chunk_id": context_id,
                        "context_hit": bool(context_rank) if answerable else None,
                        "context_reciprocal_rank": (
                            1 / context_rank
                            if answerable and context_rank
                            else 0.0
                        ),
                        "top_results": [_chunk_record(chunk) for chunk in top_chunks],
                        "final_context_results": [
                            _chunk_record(chunk) for chunk in context_chunks
                        ],
                        "injected_chunk_ids": [
                            chunk.id
                            for chunk in context_chunks[len(top_chunks):]
                        ],
                        "injected_count": len(context_chunks) - len(top_chunks),
                        "embedding_model": str(ingestion_config["embedding_model"]),
                        "chunking_version": str(ingestion_config["chunking_version"]),
                    }
                )
        finally:
            retriever.close()
        mode_rows[mode] = rows

    if unresolved:
        print(f"UNRESOLVED_CITATION_COUNT={len(unresolved)}")
        for record in unresolved:
            print(
                f"id={record['item_id']} source={record['source']} "
                f"law={record['law']} clause={record['clause']} "
                f"closest={record['closest_clauses']}"
            )
        return 1

    all_metrics: dict[str, Any] = {}
    for mode, rows in mode_rows.items():
        metrics = {
            "ordinary_top5": {
                "overall": retrieval_metrics(rows),
                "by_difficulty": grouped_metrics(rows, "difficulty"),
            },
            "final_context": {
                "overall": retrieval_metrics(
                    rows,
                    hit_field="context_hit",
                    rank_field="context_reciprocal_rank",
                ),
                "by_difficulty": grouped_metrics(
                    rows,
                    "difficulty",
                    hit_field="context_hit",
                    rank_field="context_reciprocal_rank",
                ),
            },
        }
        all_metrics[mode] = metrics
        for metric_name, groups in metrics.items():
            hit_label = "Hit@5" if metric_name == "ordinary_top5" else "Hit@context"
            for group_name, group_values in groups.items():
                entries = (
                    {"overall": group_values}
                    if group_name == "overall"
                    else group_values
                )
                for group, values in entries.items():
                    print(
                        f"variant={mode} set={metric_name} "
                        f"{group_name}={group} n={values['count']} "
                        f"{hit_label}={values['hit_rate']} MRR={values['mrr']}"
                    )

    injected_questions = [
        row
        for row in mode_rows["source_priority_v1"]
        if row["injected_count"] > 0
    ]
    print(f"DEV_QUESTIONS_WITH_INJECTIONS={len(injected_questions)}")
    for row in injected_questions:
        print(
            f"id={row['id']} injected_count={row['injected_count']} "
            f"chunk_ids={row['injected_chunk_ids']}"
        )

    print("llm_calls=0")
    print(f"golden_dev_items={len(dev_items)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    commit = current_commit()
    rows = mode_rows["source_priority_v1"]
    for row in rows:
        row["git_commit"] = commit
    (OUTPUT_DIR / "per_question.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    summary = {
        "created_at": datetime.now(UTC).isoformat(),
        "config": "source_priority_v1",
        "split": "dev",
        "golden_item_count": len(rows),
        "embedding_model": str(ingestion_config["embedding_model"]),
        "chunking_version": str(ingestion_config["chunking_version"]),
        "git_commit": commit,
        "metrics": all_metrics["source_priority_v1"],
        "baseline_metrics": all_metrics["baseline"],
        "dev_questions_with_injections": [
            {
                "id": row["id"],
                "injected_count": row["injected_count"],
                "injected_chunk_ids": row["injected_chunk_ids"],
            }
            for row in injected_questions
        ],
        "unresolved_citation_count": 0,
    }
    summary_path = OUTPUT_DIR / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"summary={summary_path}")
    print(f"per_question={OUTPUT_DIR / 'per_question.jsonl'}")
    return 0


def _best_expected_rank(
    chunks: list[Any],
    expected_ids: set[str],
) -> tuple[int | None, str | None]:
    matches = [
        (rank, chunk.id)
        for rank, chunk in enumerate(chunks, start=1)
        if chunk.id in expected_ids
    ]
    return min(matches, default=(None, None))


def _chunk_record(chunk: Any) -> dict[str, Any]:
    return {
        "id": chunk.id,
        "source": chunk.source,
        "clause": chunk.clause,
        "score": chunk.score,
        "found_by": chunk.found_by,
    }


if __name__ == "__main__":
    raise SystemExit(main())
