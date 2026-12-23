from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .config import get_settings
from .languages import normalize_language
from .pipeline import RAGPipeline
from .retrieval import HybridRetriever, load_corpus
from .schemas import QueryRequest, QueryResponse
from .tracing import TraceStore

RETRIEVAL_WARMUP_QUERIES = {
    "en": "What is a corporation?",
    "hi": "कॉर्पोरेशन क्या है?",
    "ta": "ஒரு நிறுவனம் என்பது என்ன?",
    "te": "కార్పొరేషన్ అంటే ఏమిటి?",
    "bn": "কর্পোরেশন কী?",
    "gu": "કોર્પોરેશન શું છે?",
    "mr": "कॉर्पोरेशन म्हणजे काय?",
    "kn": "ಕಾರ್ಪೊರೇಷನ್ ಎಂದರೇನು?",
    "ml": "ഒരു കോർപ്പറേഷൻ എന്താണ്?",
    "pa": "ਕਾਰਪੋਰੇਸ਼ਨ ਕੀ ਹੈ?",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    app.state.traces = TraceStore(settings.resolved_trace_db_path)
    retriever = HybridRetriever(
        load_corpus(settings.resolved_corpus_path),
        preload_reranker=True,
        embedding_cache_dir=settings.resolved_corpus_path.parent,
        reranker_device=settings.reranker_device or None,
    )
    fallback_retriever = None
    full_corpus_path = settings.resolved_full_corpus_path
    if full_corpus_path and full_corpus_path.exists():
        fallback_retriever = HybridRetriever(
            load_corpus(full_corpus_path),
            preload_reranker=False,
            embedding_cache_dir=full_corpus_path.parent,
            reranker_device=settings.reranker_device or None,
        )
        fallback_retriever.share_inference_models(retriever)
    app.state.pipeline = RAGPipeline(
        settings, retriever, app.state.traces, fallback_retriever
    )
    # Run the real query path before accepting traffic. This moves lazy MPS,
    # tokenizer, FAISS, and reranker work out of the first user's request and
    # primes the first suggestion in every supported language without any API call.
    for language, query in RETRIEVAL_WARMUP_QUERIES.items():
        retriever.search(query, language, settings.top_k, settings.rerank_candidates)
    if fallback_retriever:
        # Compile the larger reranker batch once during startup. Without this,
        # the first query that needs the full index can pay an extra ~800 ms.
        fallback_retriever.search(
            RETRIEVAL_WARMUP_QUERIES["en"],
            "en",
            settings.top_k,
            settings.full_rerank_candidates,
        )
    await app.state.pipeline.providers.warmup()
    try:
        yield
    finally:
        await app.state.pipeline.providers.close()


app = FastAPI(title="Dhvani Voice RAG", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    settings = app.state.settings
    primary = app.state.pipeline.retriever
    complete = app.state.pipeline.fallback_retriever or primary
    return {
        "status": "ok",
        "mode": settings.app_mode,
        "corpus_chunks": len(complete.chunks),
        "primary_chunks": len(primary.chunks),
        "full_index_enabled": app.state.pipeline.fallback_retriever is not None,
        "languages": {
            language: len(indices)
            for language, indices in complete.language_indices.items()
        },
        "providers": {
            "cerebras": bool(settings.cerebras_api_key),
            "groq": bool(settings.groq_api_key),
            "sarvam": bool(settings.sarvam_api_key),
        },
        "generation": {
            "primary": settings.llm_provider,
            "fallback_enabled": settings.llm_fallback_enabled,
        },
    }


@app.post("/api/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    state = await app.state.pipeline.invoke(request.query, request.language, request.provider)
    return _response(state)


@app.post("/api/query/stream")
async def query_stream(request: QueryRequest):
    async def events():
        yield _sse("status", {"stage": "processing"})
        try:
            state = await app.state.pipeline.invoke(
                request.query, request.language, request.provider
            )
        except Exception as exc:  # noqa: BLE001 - SSE must convert graph failures into an event
            yield _sse(
                "error",
                {
                    "message": "The RAG pipeline failed. Check the backend terminal for details.",
                    "type": type(exc).__name__,
                },
            )
            return
        response = _response(state).model_dump()
        for token in response["answer"].split():
            yield _sse("token", {"text": token + " "})
        yield _sse("result", response)

    return StreamingResponse(
        events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
    )


@app.post("/api/voice/stream")
async def voice_stream(file: Annotated[UploadFile, File()]):
    if not file.content_type or not (
        file.content_type.startswith("audio/") or file.content_type == "video/webm"
    ):
        raise HTTPException(415, "Upload an audio file")
    audio = await file.read()

    async def events():
        yield _sse("status", {"stage": "transcribing"})
        try:
            state = await app.state.pipeline.invoke_audio(
                audio, file.filename or "voice.webm", file.content_type or "audio/webm"
            )
        except Exception as exc:  # noqa: BLE001 - SSE must convert graph failures into an event
            yield _sse(
                "error",
                {
                    "message": str(exc),
                    "type": type(exc).__name__,
                },
            )
            return
        response = _response(state).model_dump()
        yield _sse("transcript", {"text": response["transcript"], "language": response["language"]})
        for token in response["answer"].split():
            yield _sse("token", {"text": token + " "})
        yield _sse("result", response)

    return StreamingResponse(
        events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
    )


@app.post("/api/transcribe")
async def transcribe(file: Annotated[UploadFile, File()]):
    if not file.content_type or not (
        file.content_type.startswith("audio/") or file.content_type == "video/webm"
    ):
        raise HTTPException(415, "Upload an audio file")
    try:
        result = await app.state.pipeline.providers.transcribe(
            await file.read(), file.filename or "audio.webm", file.content_type
        )
        transcript = result.get("transcript") or result.get("text") or ""
        language = result.get("language_code") or result.get("language")
        return {
            "transcript": transcript,
            "language": normalize_language(language, transcript),
            "transcription_provider": result.get("transcription_provider"),
            "raw": result,
        }
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.get("/api/runs/{run_id}")
async def run_trace(run_id: str):
    events = app.state.traces.get_run(run_id)
    if not events:
        raise HTTPException(404, "Run not found")
    return {"run_id": run_id, "events": events}


def _response(state) -> QueryResponse:
    return QueryResponse(
        run_id=state["run_id"],
        transcript=state["transcript"],
        language=state["language"],
        answer=state["answer"],
        provider=state.get("provider") or "none",
        transcription_provider=state.get("transcription_provider"),
        chunks=state.get("chunks", []),
        guardrail=state.get("guardrail", "passed"),
        guardrail_reason=state.get("guardrail_reason"),
        timings_ms=state.get("timings_ms", {}),
        retrieval_tier=state.get("retrieval_tier", "primary"),
    )


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
