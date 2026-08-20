from __future__ import annotations

import argparse
import json
from pathlib import Path

from .ingest_msmarco import LANGUAGE_FILE_CODES


def build_queries(languages: list[str], per_language: int, output: Path) -> list[dict]:
    from datasets import load_dataset

    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for language in languages:
        source_language = "hi" if language == "en" else language
        file_code = LANGUAGE_FILE_CODES[source_language]
        dataset = load_dataset(
            "parquet",
            data_files={
                "validation": (
                    f"hf://datasets/ai4bharat/MSMARCO-XI/validation/{file_code}val.parquet"
                )
            },
            split="validation",
            streaming=True,
        )
        added = 0
        for row in dataset.take(per_language * 10):
            selected = row["passages"]["is_selected"]
            position = next((index for index, value in enumerate(selected) if value), None)
            query = row.get("Eng_Query") if language == "en" else row.get("query")
            if position is None or not query:
                continue
            key = (language, query)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "query": query.strip(),
                    "language": language,
                    "relevant_id": f"{row['query_id']}:{position}",
                }
            )
            added += 1
            if added >= per_language:
                break
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["en", "hi", "ta", "te", "bn", "gu", "mr", "kn", "ml", "pa"],
    )
    parser.add_argument("--per-language", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("data/index/eval_queries.jsonl"))
    args = parser.parse_args()
    queries = build_queries(args.languages, args.per_language, args.output)
    print(json.dumps({"queries": len(queries), "output": str(args.output)}))
