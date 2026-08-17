from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .config import get_settings
from .pipeline import RAGPipeline
from .providers import transcribe_sarvam
from .retrieval import HybridRetriever, load_corpus
from .schemas import QueryRequest, QueryResponse
from .tracing import TraceStore


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    app.state.traces = TraceStore(settings.resolved_trace_db_path)
    app.state.pipeline = RAGPipeline(
        settings, HybridRetriever(load_corpus(settings.resolved_corpus_path)), app.state.traces
    )
    yield


app = FastAPI(title="Goa Voice RAG", version="0.1.0", lifespan=lifespan)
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
    return {
        "status": "ok",
        "mode": settings.app_mode,
        "corpus_chunks": len(app.state.pipeline.retriever.chunks),
        "providers": {
            "cerebras": bool(settings.cerebras_api_key),
            "groq": bool(settings.groq_api_key),
            "sarvam": bool(settings.sarvam_api_key),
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
        state = await app.state.pipeline.invoke(request.query, request.language, request.provider)
        response = _response(state).model_dump()
        for token in response["answer"].split():
            yield _sse("token", {"text": token + " "})
            await asyncio.sleep(0.008)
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
        state = await app.state.pipeline.invoke_audio(
            audio, file.filename or "voice.webm", file.content_type or "audio/webm"
        )
        response = _response(state).model_dump()
        yield _sse("transcript", {"text": response["transcript"], "language": response["language"]})
        for token in response["answer"].split():
            yield _sse("token", {"text": token + " "})
            await asyncio.sleep(0.008)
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
        result = await transcribe_sarvam(
            await file.read(), file.filename or "audio.webm", file.content_type, app.state.settings
        )
        transcript = result.get("transcript") or result.get("text") or ""
        language = result.get("language_code") or result.get("language")
        return {"transcript": transcript, "language": language, "raw": result}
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
        chunks=state.get("chunks", []),
        guardrail=state.get("guardrail", "passed"),
        guardrail_reason=state.get("guardrail_reason"),
        timings_ms=state.get("timings_ms", {}),
    )


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
