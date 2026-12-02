"""Export a stratified judge-review sample and calculate human agreement."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = ROOT / "eval" / "results"
CSV_PATH = ROOT / "eval" / "judge_validation.csv"
VERDICTS = {"correct", "partially_correct", "incorrect"}
FIELDS = (
    "id",
    "question",
    "expected_ruling",
    "system_ruling",
    "system_explanation",
    "judge_verdict",
    "human_verdict",
)


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation results are missing: {path}")
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _select_stratified(rows: list[dict[str, Any]], count: int = 20) -> list[dict[str, Any]]:
    candidates = [
        row
        for row in rows
        if row.get("split") == "dev"
        and row.get("answerable") is True
        and row.get("abstained") is False
    ]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sorted(candidates, key=lambda value: str(value["id"])):
        grouped[str(row["difficulty"])].append(row)
    selected: list[dict[str, Any]] = []
    difficulty_order = ("easy", "medium", "brutal")
    while len(selected) < count:
        added = False
        for difficulty in difficulty_order:
            if grouped[difficulty]:
                selected.append(grouped[difficulty].pop(0))
                added = True
                if len(selected) == count:
                    break
        if not added:
            break
    if len(selected) < count:
        raise ValueError(
            f"Only {len(selected)} non-abstained answerable dev answers are available; "
            f"{count} are required."
        )
    return selected


def export_sample(name: str, output_path: Path = CSV_PATH) -> int:
    rows = _read_rows(RESULTS_ROOT / name / "per_question.jsonl")
    selected = _select_stratified(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in selected:
            writer.writerow(
                {
                    "id": row["id"],
                    "question": row["question"],
                    "expected_ruling": row["expected_ruling"],
                    "system_ruling": row["ruling"],
                    "system_explanation": row["explanation"],
                    "judge_verdict": row.get("judge_verdict") or "",
                    "human_verdict": "",
                }
            )
    counts: dict[str, int] = defaultdict(int)
    for row in selected:
        counts[str(row["difficulty"])] += 1
    print(f"exported={len(selected)} path={output_path}")
    print(f"by_difficulty={dict(sorted(counts.items()))}")
    return 0


def report_agreement(path: Path = CSV_PATH) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"Judge validation CSV is missing: {path}")
    compared = 0
    agreements = 0
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            human = row["human_verdict"].strip()
            judge = row["judge_verdict"].strip()
            if not human or not judge:
                continue
            if human not in VERDICTS or judge not in VERDICTS:
                raise ValueError(f"Unsupported verdict for id={row['id']}.")
            compared += 1
            agreements += human == judge
    if not compared:
        print("agreement=unavailable compared=0; fill human_verdict first.")
        return 0
    print(
        f"agreement={agreements / compared:.4f} "
        f"agreements={agreements} compared={compared}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    export_parser = subparsers.add_parser("export")
    export_parser.add_argument("--name", required=True)
    agreement_parser = subparsers.add_parser("agreement")
    agreement_parser.add_argument("--path", type=Path, default=CSV_PATH)
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            return export_sample(args.name)
        return report_agreement(args.path)
    except (FileNotFoundError, ValueError) as error:
        print(f"JUDGE_VALIDATION_BLOCKED: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
