"""Run the local golden-set harness across dev and test splits."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Iterable

from referee_rag.config import load_config
from referee_rag.pipeline import run_pipeline
from referee_rag.schemas import GoldenItem

from .langsmith_utils import upload_dataset, run_experiment
from .metrics import abstention_accuracy, citation_accuracy, mean_reciprocal_rank, recall_at_k


def git_commit() -> str:
    """Return the short Git commit hash or an unknown marker."""

    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def read_golden(path: Path) -> list[GoldenItem]:
    """Read a JSON Lines golden set."""

    items: list[GoldenItem] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(GoldenItem.model_validate_json(line))
    return items


def average(items: Iterable[float]) -> float:
    """Return a stable arithmetic mean."""

    values = list(items)
    return sum(values) / len(values) if values else 0.0


def main() -> None:
    """Evaluate repeated runs and write local result artifacts."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="baseline")
    parser.add_argument("--name", default="baseline_v1")
    parser.add_argument("--langsmith", action="store_true")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--golden", type=Path, default=Path("eval/golden_set.example.jsonl"))
    args = parser.parse_args()

    config = load_config(args.config)
    items = read_golden(args.golden)
    if args.langsmith:
        upload_dataset(args.name, [item.model_dump() for item in items])

    output = Path("eval/results") / args.name
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps({
        "config_name": args.config,
        **config.model_dump(),
        "git_commit": git_commit(),
    }, indent=2), encoding="utf-8")

    per_question = output / "per_question.jsonl"
    summary: dict[str, dict[str, float]] = {}
    for split in sorted(set(item.split for item in items)):
        rows: list[dict] = []
        for item in (entry for entry in items if entry.split == split):
            for repeat in range(args.repeat):
                response = run_pipeline(item.question, config)
                citations = [citation.id for citation in response.citations]
                retrieved = [chunk.id for chunk in response.retrieved_chunks]
                row = {
                    "id": item.id,
                    "category": item.category,
                    "split": split,
                    "repeat": repeat,
                    "recall_at_k": recall_at_k(set(item.expected_citations), retrieved, config.top_k),
                    "mrr": mean_reciprocal_rank(set(item.expected_citations), retrieved),
                    "citation_accuracy": citation_accuracy(set(item.expected_citations), citations),
                    "abstention_accuracy": abstention_accuracy(item.answerable, response.abstained),
                    "response": response.model_dump(),
                }
                rows.append(row)
        with per_question.open("a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        metric_names = ["recall_at_k", "mrr", "citation_accuracy", "abstention_accuracy"]
        summary[split] = {name: average(row[name] for row in rows) for name in metric_names}

    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.langsmith:
        run_experiment(args.name, args.name, lambda inputs: run_pipeline(inputs["question"], config).model_dump())


if __name__ == "__main__":
    main()
