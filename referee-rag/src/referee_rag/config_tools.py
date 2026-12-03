"""Command-line tools for deriving named pipeline configurations."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from .config import CONFIG_DIR

TECHNIQUE_FLAGS = {
    "hybrid",
    "metadata_filter",
    "source_priority",
    "decomposition",
    "cross_ref",
    "rerank",
    "verify",
}


def derive_config(parent: str, name: str, changes: list[str]) -> Path:
    """Write a new config by changing only named boolean technique flags."""

    parent_path = CONFIG_DIR / f"{parent}.yaml"
    if not parent_path.is_file():
        raise FileNotFoundError(f"Unknown parent config: {parent_path}")
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("The new config name must be a simple filename stem.")
    output_path = CONFIG_DIR / f"{name}.yaml"
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing config: {output_path}")

    data = yaml.safe_load(parent_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Parent config must be a mapping: {parent_path}")
    parsed_changes: dict[str, bool] = {}
    for assignment in changes:
        flag, separator, value = assignment.partition("=")
        if not separator or flag not in TECHNIQUE_FLAGS:
            raise ValueError(
                f"Only technique flags may be set: {sorted(TECHNIQUE_FLAGS)}"
            )
        if flag in parsed_changes:
            raise ValueError(f"Technique flag was set more than once: {flag}")
        normalized = value.casefold()
        if normalized not in {"true", "false"}:
            raise ValueError(f"Technique flag values must be true or false: {assignment}")
        parsed_changes[flag] = normalized == "true"

    for flag, value in parsed_changes.items():
        data[flag] = value
    output_path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Derive a named pipeline config.")
    commands = parser.add_subparsers(dest="command", required=True)
    derive = commands.add_parser("derive")
    derive.add_argument("--parent", required=True)
    derive.add_argument("--name", required=True)
    derive.add_argument("--set", dest="changes", action="append", default=[])
    args = parser.parse_args()
    path = derive_config(args.parent, args.name, args.changes)
    print(f"derived_config={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
