from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from app.config import Settings
from app.pipeline import RAGPipeline
from app.retrieval import HybridRetriever, load_corpus
from app.tracing import TraceStore

PERCENTILES = (50, 70, 90, 100)


def percentile(values: list[float], percent: int) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * percent / 100
    lower, upper = int(position), min(int(position) + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


async def benchmark(
    query_count: int, mode: str, provider: str | None, output_dir: Path
) -> tuple[list[dict], list[dict]]:
    os.environ["APP_MODE"] = mode
    settings = Settings(
        app_mode=mode,
        llm_provider=provider or "cerebras",
        trace_db_path=output_dir / "benchmark-runs.db",
    )
    if mode == "live" and provider and not getattr(settings, f"{provider}_api_key"):
        raise SystemExit(f"{provider.upper()}_API_KEY is required for live benchmark")
    pipeline = RAGPipeline(
        settings,
        HybridRetriever(load_corpus(Path("data/sample_corpus.jsonl")), use_ml=False),
        TraceStore(settings.trace_db_path),
    )
    source_queries = [
        json.loads(line)
        for line in Path("data/eval_queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    queries = [source_queries[i % len(source_queries)] for i in range(query_count)]
    raw = []
    for index, item in enumerate(queries):
        started = time.perf_counter()
        state = await pipeline.invoke(item["query"], item["language"], provider)
        raw.append(
            {
                "index": index,
                "language": item["language"],
                "provider": state.get("provider", "none"),
                "total": (time.perf_counter() - started) * 1000,
                **state["timings_ms"],
            }
        )
    summary = summarize(raw)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / f"latency_raw_{mode}_{provider or 'default'}.csv", raw)
    write_csv(output_dir / f"latency_summary_{mode}_{provider or 'default'}.csv", summary)
    write_markdown(output_dir / f"latency_summary_{mode}_{provider or 'default'}.md", summary)
    write_chart(output_dir / f"latency_{mode}_{provider or 'default'}.png", summary, mode)
    return raw, summary


def summarize(raw: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in raw:
        groups[(row["provider"], "all")].append(row)
        groups[(row["provider"], row["language"])].append(row)
    stages = (
        "transcribe",
        "classify_intent",
        "retrieve",
        "grounding_check",
        "generate",
        "postcheck",
        "total",
    )
    rows = []
    for (provider, language), items in sorted(groups.items()):
        for stage in stages:
            values = [item.get(stage, 0.0) for item in items]
            rows.append(
                {
                    "provider": provider,
                    "language": language,
                    "stage": stage,
                    "n": len(values),
                    **{f"p{p}": round(percentile(values, p), 3) for p in PERCENTILES},
                }
            )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: list[dict]) -> None:
    lines = [
        "| Provider | Language | Stage | N | P50 ms | P70 ms | P90 ms | P100 ms |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['provider']} | {row['language']} | {row['stage']} | {row['n']} | {row['p50']:.3f} | {row['p70']:.3f} | {row['p90']:.3f} | {row['p100']:.3f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_chart(path: Path, rows: list[dict], mode: str) -> None:
    import matplotlib.pyplot as plt

    selected = [
        row
        for row in rows
        if row["language"] == "all" and row["stage"] in {"retrieve", "generate", "total"}
    ]
    labels = [row["stage"] for row in selected]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(labels, [row["p50"] for row in selected], label="P50", color="#14b8a6")
    ax.scatter(labels, [row["p100"] for row in selected], label="P100", color="#f97316", zorder=3)
    ax.set_ylabel("Latency (ms)")
    ax.set_title(f"Pipeline latency — {mode} mode")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=int, default=60)
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--provider", choices=["cerebras", "groq"])
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    raw, summary = asyncio.run(benchmark(args.queries, args.mode, args.provider, args.output_dir))
    print(json.dumps({"runs": len(raw), "summary_rows": len(summary)}, indent=2))
