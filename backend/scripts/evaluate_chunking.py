from __future__ import annotations

import csv
import json
from pathlib import Path

from app.chunking import Passage, chunk_passages
from app.retrieval import HybridRetriever, load_corpus


def evaluate(output_dir: Path = Path("artifacts")) -> list[dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    source_chunks = load_corpus(Path("data/sample_corpus.jsonl"))
    passages = [
        Passage(c.source_passage_id, c.text, c.language, c.is_relevant) for c in source_chunks
    ]
    queries = [
        json.loads(line)
        for line in Path("data/eval_queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = []
    for strategy in ("fixed", "semantic", "native", "metadata"):
        chunks = chunk_passages(passages, strategy)
        retriever = HybridRetriever(chunks, use_ml=False)
        hits_at_3 = hits_at_5 = relevant_at_3 = 0
        for item in queries:
            results = retriever.search(item["query"], item["language"], top_k=5)
            ids = [result.source_passage_id for result in results]
            hits_at_3 += item["relevant_id"] in ids[:3]
            hits_at_5 += item["relevant_id"] in ids[:5]
            relevant_at_3 += sum(source_id == item["relevant_id"] for source_id in ids[:3])
        count = len(queries)
        rows.append(
            {
                "strategy": strategy,
                "chunks": len(chunks),
                "queries": count,
                "recall@3": hits_at_3 / count,
                "recall@5": hits_at_5 / count,
                "precision@3": relevant_at_3 / (count * 3),
            }
        )
    _write_csv(output_dir / "chunking_ablation.csv", rows)
    _write_markdown(output_dir / "chunking_ablation.md", rows)
    _write_chart(output_dir / "chunking_ablation.png", rows)
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, rows: list[dict]) -> None:
    lines = [
        "| Strategy | Chunks | Queries | Recall@3 | Recall@5 | Precision@3 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['strategy']} | {row['chunks']} | {row['queries']} | {row['recall@3']:.3f} | {row['recall@5']:.3f} | {row['precision@3']:.3f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_chart(path: Path, rows: list[dict]) -> None:
    import matplotlib.pyplot as plt

    labels = [row["strategy"] for row in rows]
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(
        [i - 0.18 for i in x],
        [row["recall@3"] for row in rows],
        0.36,
        label="Recall@3",
        color="#14b8a6",
    )
    ax.bar(
        [i + 0.18 for i in x],
        [row["precision@3"] for row in rows],
        0.36,
        label="Precision@3",
        color="#f59e0b",
    )
    ax.set_xticks(list(x), labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Chunking strategy ablation (offline evaluation corpus)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
