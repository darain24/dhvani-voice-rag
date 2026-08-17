from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field

Language = Literal["en", "hi", "ta", "te", "bn", "unknown"]


class Chunk(BaseModel):
    id: str
    text: str
    language: str
    source_passage_id: str
    position: int = 0
    is_relevant: bool | None = None


class RetrievedChunk(Chunk):
    dense_score: float = 0.0
    sparse_score: float = 0.0
    fused_score: float = 0.0
    rerank_score: float = 0.0
    language_match: bool = False


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    language: str | None = None
    provider: str | None = None


class QueryResponse(BaseModel):
    run_id: str
    transcript: str
    language: str
    answer: str
    provider: str
    chunks: list[RetrievedChunk] = []
    guardrail: str = "passed"
    guardrail_reason: str | None = None
    timings_ms: dict[str, float] = {}


class PipelineState(TypedDict, total=False):
    run_id: str
    query: str
    transcript: str
    language: str
    requested_language: str | None
    provider: str | None
    chunks: list[dict[str, Any]]
    answer: str
    guardrail: str
    guardrail_reason: str | None
    timings_ms: dict[str, float]
    retry_counts: dict[str, int]
    audio: bytes
    audio_filename: str
    audio_content_type: str
