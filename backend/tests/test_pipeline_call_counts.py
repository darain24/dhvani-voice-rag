from types import SimpleNamespace

import pytest

from app.pipeline import RAGPipeline
from app.schemas import RetrievedChunk


class TraceSpy:
    def __init__(self):
        self.calls = []

    def write(self, *args):
        self.calls.append(args)


async def test_failed_external_node_is_not_retried():
    pipeline = object.__new__(RAGPipeline)
    pipeline.settings = SimpleNamespace(request_timeout_seconds=1.0)
    pipeline.traces = TraceSpy()
    attempts = 0

    async def fail_once(state):
        nonlocal attempts
        attempts += 1
        raise RuntimeError("provider failure")

    wrapped = pipeline._node("generate", fail_once)

    with pytest.raises(RuntimeError, match="provider failure"):
        await wrapped({"run_id": "test-run", "timings_ms": {}, "retry_counts": {}})

    assert attempts == 1
    assert len(pipeline.traces.calls) == 1
    assert pipeline.traces.calls[0][4] == 0


class RetrieverSpy:
    def __init__(self, rerank_score: float):
        self.calls = []
        self.rerank_score = rerank_score

    def search(self, query, language, top_k, candidates):
        self.calls.append((query, language, top_k, candidates))
        return [
            RetrievedChunk(
                id=f"{language}-{self.rerank_score}",
                text="Grounded passage",
                language=language,
                source_passage_id="source-1",
                language_match=True,
                rerank_score=self.rerank_score,
            )
        ]


def retrieval_pipeline(primary, fallback):
    pipeline = object.__new__(RAGPipeline)
    pipeline.settings = SimpleNamespace(
        top_k=5,
        rerank_candidates=10,
        full_rerank_candidates=50,
        grounding_threshold=0.20,
    )
    pipeline.retriever = primary
    pipeline.fallback_retriever = fallback
    return pipeline


@pytest.mark.asyncio
async def test_full_index_is_skipped_when_primary_context_is_sufficient():
    primary = RetrieverSpy(0.80)
    fallback = RetrieverSpy(0.90)

    output = await retrieval_pipeline(primary, fallback)._retrieve(
        {"transcript": "What is a corporation?", "language": "en"}
    )

    assert output["retrieval_tier"] == "primary"
    assert len(primary.calls) == 1
    assert fallback.calls == []


@pytest.mark.asyncio
async def test_full_index_is_used_once_when_primary_context_is_insufficient():
    primary = RetrieverSpy(0.05)
    fallback = RetrieverSpy(0.90)

    output = await retrieval_pipeline(primary, fallback)._retrieve(
        {"transcript": "A topic outside the primary subset", "language": "en"}
    )

    assert output["retrieval_tier"] == "full"
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 1
    assert fallback.calls[0][3] == 50
