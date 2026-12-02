from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from referee_rag.ingestion.clean import (  # noqa: E402
    classify_logo_footer_line,
    sanitize_control_characters,
)

RAW_FILES = (
    ROOT / "data" / "processed" / "laws_book.md",
    ROOT / "data" / "processed" / "circular_33.md",
    ROOT / "data" / "processed" / "circular_34.md",
)
MAX_DISTINCT_LINES = 40


def main() -> int:
    counts: Counter[str] = Counter()
    distinct: dict[str, Counter[str]] = {}
    for path in RAW_FILES:
        if not path.exists():
            raise FileNotFoundError(f"Raw markdown is missing: {path}")
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = sanitize_control_characters(raw_line).strip()
            rule = classify_logo_footer_line(line)
            if rule is None:
                continue
            counts[rule] += 1
            distinct.setdefault(line, Counter())[rule] += 1

    for rule in ("a", "b", "c"):
        print(f"removed_by_rule_{rule}={counts[rule]}")
    print(f"distinct_removed_lines={len(distinct)}")
    for index, (line, occurrences) in enumerate(distinct.items(), start=1):
        if index > MAX_DISTINCT_LINES:
            break
        rule_counts = ",".join(
            f"{rule}:{occurrences[rule]}" for rule in ("a", "b", "c") if occurrences[rule]
        )
        print(f"{index}. rules={rule_counts} first60={line[:60]!r}")
    if len(distinct) > MAX_DISTINCT_LINES:
        print(f"distinct_lines_not_shown={len(distinct) - MAX_DISTINCT_LINES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
