"""Compare saved evaluation summaries without reading question text."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _metrics(run: str, split: str) -> dict[str, Any]:
    path = RESULTS_DIR / run / "summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing summary for run {run}: {path}")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if split == "all":
        return summary["overall"]
    try:
        return summary["by_split"][split]
    except KeyError as error:
        raise ValueError(f"Run {run} has no saved split={split} metrics.") from error


def _format(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    args = parser.parse_args(argv)
    summaries = {run: _metrics(run, args.split) for run in args.runs}
    include_faithfulness = any(
        isinstance(metrics.get("faithfulness"), dict)
        and metrics["faithfulness"].get("count", 0) > 0
        for metrics in summaries.values()
    )
    columns = [
        "run",
        "count",
        "correct/partial/incorrect",
        "ruling_correct_rate",
        "citation_hit",
        "citation_recall",
        "invalid_citation_rate",
        "abstention_accuracy",
        "false_abstain_rate",
        "miss_rate",
        "retrieval_hit_at_5",
        "mrr",
        "mean_latency_ms",
        "mean_wait_ms",
        "mean_would_cost_usd",
    ]
    if include_faithfulness:
        columns.append("faithfulness")
    print("\t".join(columns))
    for run, metrics in summaries.items():
        verdicts = metrics.get("ruling_correct", {})
        answerable = int(metrics.get("answerable_count", 0))
        ruling_rate = (
            (verdicts.get("correct", 0) + 0.5 * verdicts.get("partially_correct", 0))
            / answerable
            if answerable else None
        )
        values = [
            run,
            metrics.get("count"),
            "/".join(
                str(verdicts.get(key, 0))
                for key in ("correct", "partially_correct", "incorrect")
            ),
            ruling_rate,
            metrics.get("citation_hit"),
            metrics.get("citation_recall"),
            metrics.get("invalid_citation_rate"),
            metrics.get("abstention_accuracy"),
            metrics.get("false_abstain_rate"),
            metrics.get("miss_rate"),
            metrics.get("retrieval_hit_at_5"),
            metrics.get("mrr"),
            metrics.get("mean_latency_ms"),
            metrics.get("mean_wait_ms"),
            metrics.get("mean_would_cost_usd"),
        ]
        if include_faithfulness:
            faith = metrics.get("faithfulness") or {}
            values.append(faith.get("score"))
        print("\t".join(_format(value) for value in values))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
