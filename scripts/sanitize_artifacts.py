#!/usr/bin/env python3
"""Copy benchmark JSON into a publication directory without generated text.

Source files under results/raw are never modified. Only fields named
``output_text`` are removed; timing, token counts, environment, and flags remain.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def strip_generated_text(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: strip_generated_text(item)
            for key, item in value.items()
            if key != "output_text"
        }
    if isinstance(value, list):
        return [strip_generated_text(item) for item in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Raw JSON files under results/raw")
    parser.add_argument("--output-dir", type=Path, default=Path("results/public"))
    args = parser.parse_args()

    repo_root = Path.cwd().resolve()
    raw_root = (repo_root / "results/raw").resolve()
    output_root = args.output_dir.resolve()
    if output_root == raw_root or raw_root in output_root.parents:
        parser.error("--output-dir must be outside results/raw")

    for source_arg in args.inputs:
        source = source_arg.resolve()
        try:
            relative = source.relative_to(raw_root)
        except ValueError:
            parser.error(f"input must be inside results/raw: {source_arg}")
        data = json.loads(source.read_text(encoding="utf-8"))
        clean = strip_generated_text(data)
        clean["publication_sanitization"] = {
            "removed_fields": ["output_text"],
            "source_path": (Path("results/raw") / relative).as_posix(),
        }
        destination = output_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(clean, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(destination.relative_to(repo_root))


if __name__ == "__main__":
    main()
