from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def balance(source: Path, output: Path, per_language: int, seed: int = 42) -> dict[str, int]:
    grouped: dict[str, list[tuple[int, str, bool]]] = defaultdict(list)
    with source.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            item = json.loads(line)
            grouped[item["language"]].append((index, line, bool(item.get("is_relevant"))))

    rng = random.Random(seed)
    selected: list[tuple[int, str]] = []
    counts: dict[str, int] = {}
    for language, items in grouped.items():
        relevant = [(index, line) for index, line, is_relevant in items if is_relevant]
        negatives = [(index, line) for index, line, is_relevant in items if not is_relevant]
        keep = relevant[:per_language]
        remaining = max(0, per_language - len(keep))
        keep.extend(rng.sample(negatives, min(remaining, len(negatives))))
        selected.extend(keep)
        counts[language] = len(keep)

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_suffix(output.suffix + ".tmp")
    with temporary_output.open("w", encoding="utf-8") as handle:
        for _, line in sorted(selected):
            handle.write(line if line.endswith("\n") else line + "\n")
    temporary_output.replace(output)
    return dict(sorted(counts.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-language", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    counts = balance(args.source, args.output, args.per_language, args.seed)
    print(json.dumps({"chunks": sum(counts.values()), "languages": counts}, indent=2))
