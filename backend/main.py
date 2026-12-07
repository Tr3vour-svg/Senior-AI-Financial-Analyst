"""FastAPI service for the Senior AI Financial Analyst.

Run from the repository root:

    uvicorn backend.main:app --reload            # needs `pip install -e .`
    # or: PYTHONPATH=src uvicorn backend.main:app --reload

Endpoints
    GET    /health
    POST   /analyze                 full answer as JSON
    POST   /analyze/stream          newline-delimited JSON events (status/token/complete/error)
    GET    /conversation/{thread}   conversation history
    DELETE /conversation/{thread}   clear a conversation
    GET    /evaluation/samples      captured question/answer/context samples
    POST   /evaluation/reset        clear the sample buffer
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from typing import Any, Dict, Iterator, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from financial_analyst.config import get_settings
from financial_analyst.pipeline import AnalystPipeline

log = logging.getLogger("financial_analyst.api")

_pipeline: Optional[AnalystPipeline] = None
_pipeline_lock = threading.Lock()


def get_pipeline() -> AnalystPipeline:
    """Create the pipeline on first use (the first request pays the start-up cost)."""
    global _pipeline
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:
                _pipeline = AnalystPipeline.from_settings()
    return _pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up so configuration errors show at start-up, not on the first user request.
    try:
        await asyncio.to_thread(get_pipeline)
        log.info("Pipeline ready (index=%s)", get_settings().index_name)
    except Exception:
        log.exception("Pipeline failed to initialise; /health will report it.")
    yield


app = FastAPI(title="Senior AI Financial Analyst API", version="0.1.0", lifespan=lifespan)

# Restrict origins in production with CORS_ORIGINS="https://your-ui.example.com,..."
_origins = [o.strip() for o in os.environ.get("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=_origins != ["*"],  # credentials are not allowed with a wildcard origin
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    thread_id: str = Field("default_session", max_length=100)


class ChatResponse(BaseModel):
    answer: str
    thread_id: str
    metadata: Dict[str, Any]


def _require_pipeline() -> AnalystPipeline:
    try:
        return get_pipeline()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Analyst is not ready: {exc}") from exc


@app.get("/health")
def health() -> Dict[str, Any]:
    ready, error = True, None
    try:
        pipeline = get_pipeline()
    except Exception as exc:
        ready, error, pipeline = False, str(exc), None
    return {
        "status": "healthy" if ready else "degraded",
        "retriever_ready": ready,
        "error": error,
        "streaming_supported": True,
        "samples_captured": len(pipeline.eval_buffer) if pipeline else 0,
    }


@app.post("/analyze", response_model=ChatResponse)
def analyze(request: ChatRequest) -> ChatResponse:
    """Blocking endpoint. Declared with ``def`` so FastAPI runs it in a worker thread."""
    pipeline = _require_pipeline()
    try:
        result = pipeline.ask(request.query, request.thread_id)
    except Exception as exc:
        log.exception("analyze failed")
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
    return ChatResponse(answer=result.answer, thread_id=request.thread_id, metadata=result.metadata())


def _ndjson(events: Iterator[Dict[str, Any]]) -> Iterator[str]:
    for event in events:
        yield json.dumps(event, default=str) + "\n"


@app.post("/analyze/stream")
def analyze_stream(request: ChatRequest) -> StreamingResponse:
    """Stream progress and answer tokens as newline-delimited JSON."""
    pipeline = _require_pipeline()
    return StreamingResponse(
        _ndjson(pipeline.stream(request.query, request.thread_id)),
        media_type="application/x-ndjson",
    )


@app.get("/conversation/{thread_id}")
def get_conversation(thread_id: str) -> Dict[str, Any]:
    messages = _require_pipeline().memory.messages(thread_id)
    return {"thread_id": thread_id, "conversation": messages, "length": len(messages)}


@app.delete("/conversation/{thread_id}")
def clear_conversation(thread_id: str) -> Dict[str, Any]:
    cleared = _require_pipeline().memory.clear(thread_id)
    return {"status": "cleared" if cleared else "not_found", "thread_id": thread_id}


@app.get("/evaluation/samples")
def evaluation_samples() -> Dict[str, Any]:
    samples = _require_pipeline().eval_buffer.samples()
    return {"samples": samples, "count": len(samples)}


@app.post("/evaluation/reset")
def evaluation_reset() -> Dict[str, Any]:
    removed = _require_pipeline().eval_buffer.reset()
    return {"status": "reset", "removed": removed}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
