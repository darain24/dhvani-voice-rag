from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from langgraph.graph import END, StateGraph

from .config import Settings
from .guardrails import (
    context_sufficient,
    groundedness,
    low_information_reason,
    unsafe_reason,
)
from .languages import detect_language, normalize_language
from .providers import ProviderRouter, refusal
from .retrieval import HybridRetriever
from .schemas import PipelineState, RetrievedChunk
from .tracing import TraceStore


class RAGPipeline:
    def __init__(
        self,
        settings: Settings,
        retriever: HybridRetriever,
        traces: TraceStore,
        fallback_retriever: HybridRetriever | None = None,
    ):
        self.settings, self.retriever, self.traces = settings, retriever, traces
        self.fallback_retriever = fallback_retriever
        self.providers = ProviderRouter(settings)
        self.graph = self._build_graph()

    async def invoke(
        self, query: str, language: str | None = None, provider: str | None = None
    ) -> PipelineState:
        state: PipelineState = {
            "run_id": str(uuid.uuid4()),
            "query": query,
            "transcript": query,
            "requested_language": language,
            "provider": provider,
            "timings_ms": {},
            "retry_counts": {},
        }
        return await self.graph.ainvoke(state)

    async def invoke_audio(
        self, audio: bytes, filename: str, content_type: str, provider: str | None = None
    ) -> PipelineState:
        state: PipelineState = {
            "run_id": str(uuid.uuid4()),
            "query": "",
            "transcript": "",
            "provider": provider,
            "timings_ms": {},
            "retry_counts": {},
            "audio": audio,
            "audio_filename": filename,
            "audio_content_type": content_type,
        }
        return await self.graph.ainvoke(state)

    def _build_graph(self):
        graph = StateGraph(PipelineState)
        graph.add_node("transcribe", self._node("transcribe", self._transcribe))
        graph.add_node("classify_intent", self._node("classify_intent", self._classify))
        graph.add_node("retrieve", self._node("retrieve", self._retrieve))
        graph.add_node("grounding_check", self._node("grounding_check", self._grounding))
        graph.add_node("generate", self._node("generate", self._generate))
        graph.add_node("postcheck", self._node("postcheck", self._postcheck))
        graph.add_node("refuse", self._node("refuse", self._refuse))
        graph.set_entry_point("transcribe")
        graph.add_edge("transcribe", "classify_intent")
        graph.add_conditional_edges(
            "classify_intent", lambda s: "refuse" if s.get("guardrail") == "blocked" else "retrieve"
        )
        graph.add_edge("retrieve", "grounding_check")
        graph.add_conditional_edges(
            "grounding_check", lambda s: "refuse" if s.get("guardrail") == "blocked" else "generate"
        )
        graph.add_edge("generate", "postcheck")
        graph.add_edge("postcheck", END)
        graph.add_edge("refuse", END)
        return graph.compile()

    def _node(self, name: str, function: Callable[[PipelineState], Awaitable[dict[str, Any]]]):
        async def wrapped(state: PipelineState) -> dict[str, Any]:
            started = time.perf_counter()
            try:
                # Each graph node executes exactly once. In particular, a
                # timeout or provider error must never multiply paid API calls.
                output = await asyncio.wait_for(
                    function(state), timeout=self.settings.request_timeout_seconds
                )
            except Exception as exc:
                self.traces.write(
                    state["run_id"],
                    name,
                    (time.perf_counter() - started) * 1000,
                    False,
                    0,
                    _safe(state),
                    {},
                    str(exc),
                )
                raise
            latency = (time.perf_counter() - started) * 1000
            timings = {**state.get("timings_ms", {}), name: round(latency, 3)}
            output["timings_ms"] = timings
            output["retry_counts"] = {**state.get("retry_counts", {}), name: 0}
            self.traces.write(
                state["run_id"], name, latency, True, 0, _safe(state), _safe(output), None
            )
            return output

        return wrapped

    async def _transcribe(self, state: PipelineState) -> dict[str, Any]:
        if state.get("audio"):
            result = await self.providers.transcribe(
                state["audio"],
                state.get("audio_filename", "voice.webm"),
                state.get("audio_content_type", "audio/webm"),
            )
            transcript = result.get("transcript") or result.get("text") or ""
            if not transcript:
                raise RuntimeError("Sarvam returned an empty transcript")
            language = result.get("language_code") or result.get("language")
            normalized_language = _normalize_transcription_language(language, transcript)
            return {
                "query": transcript,
                "transcript": transcript,
                "requested_language": normalized_language,
                "transcription_provider": result.get("transcription_provider"),
            }
        return {"transcript": state["query"]}

    async def _classify(self, state: PipelineState) -> dict[str, Any]:
        language = state.get("requested_language") or detect_language(state["transcript"])
        blocked_reason = unsafe_reason(state["transcript"]) or low_information_reason(
            state["transcript"]
        )
        return {
            "language": language,
            "guardrail": "blocked" if blocked_reason else "passed",
            "guardrail_reason": blocked_reason,
        }

    async def _retrieve(self, state: PipelineState) -> dict[str, Any]:
        # Keep native FAISS/PyTorch inference on the worker's main thread.
        # On macOS, running this in asyncio.to_thread can segfault; timed-out
        # thread work is also not cancellable and could be retried concurrently.
        chunks = self.retriever.search(
            state["transcript"],
            state["language"],
            self.settings.top_k,
            self.settings.rerank_candidates,
        )
        retrieval_tier = "primary"
        if self.fallback_retriever and not context_sufficient(
            chunks, self.settings.grounding_threshold
        ):
            fallback_chunks = self.fallback_retriever.search(
                state["transcript"],
                state["language"],
                self.settings.top_k,
                self.settings.full_rerank_candidates,
            )
            if context_sufficient(fallback_chunks, self.settings.grounding_threshold):
                chunks = fallback_chunks
                retrieval_tier = "full"
        return {
            "chunks": [chunk.model_dump() for chunk in chunks],
            "retrieval_tier": retrieval_tier,
        }

    async def _grounding(self, state: PipelineState) -> dict[str, Any]:
        chunks = [RetrievedChunk(**chunk) for chunk in state.get("chunks", [])]
        sufficient = context_sufficient(chunks, self.settings.grounding_threshold)
        return {
            "guardrail": "passed" if sufficient else "blocked",
            "guardrail_reason": None if sufficient else "insufficient_grounded_context",
        }

    async def _generate(self, state: PipelineState) -> dict[str, Any]:
        chunks = [RetrievedChunk(**chunk) for chunk in state["chunks"]]
        answer, provider = await self.providers.generate(
            state["transcript"],
            state["language"],
            chunks[: self.settings.generation_top_k],
            state.get("provider"),
        )
        if answer == refusal(state["language"]):
            return {
                "answer": answer,
                "provider": provider,
                "guardrail": "blocked",
                "guardrail_reason": "generation_insufficient_context",
            }
        return {"answer": answer, "provider": provider}

    async def _postcheck(self, state: PipelineState) -> dict[str, Any]:
        if state.get("guardrail") == "blocked":
            return {
                "guardrail": "blocked",
                "guardrail_reason": state.get("guardrail_reason"),
            }
        chunks = [RetrievedChunk(**chunk) for chunk in state["chunks"]]
        score = groundedness(state["answer"], chunks)
        if score < self.settings.postcheck_threshold:
            return {
                "answer": refusal(state["language"]),
                "guardrail": "blocked",
                "guardrail_reason": "postcheck_grounding_failure",
            }
        return {"guardrail": "passed", "guardrail_reason": None}

    async def _refuse(self, state: PipelineState) -> dict[str, Any]:
        return {"answer": refusal(state.get("language", "en")), "provider": "none"}


def _safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _safe(item) for key, item in value.items() if key not in {"audio"}}
    if isinstance(value, list):
        return [_safe(item) for item in value]
    return value


def _normalize_transcription_language(language: str | None, transcript: str) -> str:
    return normalize_language(language, transcript)
