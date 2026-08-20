from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.chunking import Passage, chunk_passages

LANGUAGE_FILE_CODES = {
    "as": "asm",
    "bn": "ben",
    "gu": "guj",
    "hi": "hin",
    "kn": "kan",
    "ml": "mal",
    "mr": "mar",
    "ne": "nep",
    "or": "ori",
    "pa": "pan",
    "sa": "san",
    "ta": "tam",
    "te": "tel",
    "ur": "urd",
}


def ingest(languages: list[str], limit: int, strategy: str, output: Path) -> int:
    from datasets import load_dataset

    passages: list[Passage] = []
    seen: set[tuple[str, str]] = set()
    indic_languages = [language for language in languages if language != "en"]
    if not indic_languages:
        # MSMARCO-XI has no standalone English configuration. Every Indic row
        # contains its paired English passages, so Hindi is used as the source.
        indic_languages = ["hi"]
    for language in indic_languages:
        if language not in LANGUAGE_FILE_CODES:
            supported = ", ".join(["en", *LANGUAGE_FILE_CODES])
            raise ValueError(f"Unsupported language '{language}'. Choose from: {supported}")
        file_code = LANGUAGE_FILE_CODES[language]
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
        for row_index, row in enumerate(dataset.take(limit)):
            translated = row["passages"]["Translated_passages"]
            english = row["passages"]["English_passages"]
            selected = row["passages"]["is_selected"]
            for position, text in enumerate(translated):
                key = (language, text)
                if text and key not in seen:
                    seen.add(key)
                    passages.append(
                        Passage(
                            f"{row['query_id']}:{position}",
                            text,
                            language,
                            bool(selected[position]),
                        )
                    )
            if "en" in languages:
                for position, text in enumerate(english):
                    key = ("en", text)
                    if text and key not in seen:
                        seen.add(key)
                        passages.append(
                            Passage(
                                f"{row['query_id']}:{position}",
                                text,
                                "en",
                                bool(selected[position]),
                            )
                        )
    encoder = None
    if strategy == "semantic":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("intfloat/multilingual-e5-small")
        encoder = lambda texts: model.encode(texts, normalize_embeddings=True)
    chunks = chunk_passages(passages, strategy, encoder=encoder)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_suffix(output.suffix + ".tmp")
    with temporary_output.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(chunk.model_dump_json() + "\n")
    temporary_output.replace(output)
    return len(chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--languages", nargs="+", default=["en", "hi", "ta", "te", "bn", "gu", "mr", "kn", "ml", "pa"]
    )
    parser.add_argument("--limit", type=int, default=1000, help="Rows per Indic-language config")
    parser.add_argument(
        "--strategy", choices=["fixed", "semantic", "native", "metadata"], default="metadata"
    )
    parser.add_argument("--output", type=Path, default=Path("data/index/chunks.jsonl"))
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "chunks": ingest(args.languages, args.limit, args.strategy, args.output),
                "output": str(args.output),
            }
        )
    )
