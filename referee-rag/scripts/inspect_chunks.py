"""Inspect processed chunk statistics and examples."""

import random
from pathlib import Path


def main() -> None:
    """Print a placeholder checklist until source chunks exist."""

    processed = Path("data/processed")
    files = list(processed.glob("*.md"))
    print(f"Processed markdown files: {len(files)}")
    if not files:
        print("No chunks available yet. Run ingestion after adding documents.")
        return
    for path in random.sample(files, k=min(10, len(files))):
        print(path.name, path.stat().st_size)


if __name__ == "__main__":
    main()
