from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from app.retrieval import HybridRetriever, load_corpus


def evaluate(corpus: Path, queries_path: Path, output_dir: Path, candidates: int = 10) -> dict:
    retriever = HybridRetriever(
        load_corpus(corpus),
        preload_reranker=True,
        embedding_cache_dir=corpus.parent,
    )
    queries = [
        json.loads(line)
        for line in queries_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = []
    for item in queries:
        started = time.perf_counter()
        results = retriever.search(
            item["query"], item["language"], top_k=5, candidates=candidates
        )
        latency = (time.perf_counter() - started) * 1000
        ids = [result.source_passage_id for result in results]
        rank = ids.index(item["relevant_id"]) + 1 if item["relevant_id"] in ids else None
        rows.append(
            {
                **item,
                "rank": rank,
                "latency_ms": round(latency, 3),
                "top_language": results[0].language if results else None,
            }
        )
    summary = _summarize(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "retrieval_quality_10lang.json").write_text(
        json.dumps({"summary": summary, "queries": rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "retrieval_quality_10lang.md", summary)
    return summary


def _summarize(rows: list[dict]) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    groups["all"] = rows
    for row in rows:
        groups[row["language"]].append(row)
    summary = {}
    for language, items in sorted(groups.items()):
        ranks = [item["rank"] for item in items]
        latencies = [item["latency_ms"] for item in items]
        summary[language] = {
            "queries": len(items),
            "hit_at_1": round(sum(rank == 1 for rank in ranks) / len(items), 4),
            "hit_at_3": round(sum(rank is not None and rank <= 3 for rank in ranks) / len(items), 4),
            "hit_at_5": round(sum(rank is not None and rank <= 5 for rank in ranks) / len(items), 4),
            "mrr_at_5": round(sum(1 / rank if rank else 0 for rank in ranks) / len(items), 4),
            "language_precision": round(
                sum(item["top_language"] == item["language"] for item in items) / len(items), 4
            ),
            "latency_p50_ms": round(float(np.percentile(latencies, 50)), 3),
            "latency_p90_ms": round(float(np.percentile(latencies, 90)), 3),
            "latency_p100_ms": round(max(latencies), 3),
        }
    return summary


def _write_markdown(path: Path, summary: dict) -> None:
    lines = [
        "| Language | Queries | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Language precision | P50 ms | P90 ms | P100 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for language, row in summary.items():
        lines.append(
            f"| {language} | {row['queries']} | {row['hit_at_1']:.3f} | {row['hit_at_3']:.3f} | {row['hit_at_5']:.3f} | {row['mrr_at_5']:.3f} | {row['language_precision']:.3f} | {row['latency_p50_ms']:.1f} | {row['latency_p90_ms']:.1f} | {row['latency_p100_ms']:.1f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=Path("data/index/chunks.jsonl"))
    parser.add_argument(
        "--queries", type=Path, default=Path("data/index/eval_queries.jsonl")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--candidates", type=int, default=10)
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(args.corpus, args.queries, args.output_dir, args.candidates), indent=2
        )
    )
