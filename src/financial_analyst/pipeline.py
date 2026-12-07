"""High-level pipeline: rephrase -> retrieve -> generate -> remember -> capture.

``AnalystPipeline`` is what the API, the CLI and the evaluation scripts all use.
It takes its dependencies as constructor arguments so tests can pass fakes;
``AnalystPipeline.from_settings()`` builds the real one.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List

from . import generation
from .config import Settings, configure_tracing, get_settings
from .evaluation import EvalBuffer
from .memory import ConversationMemory

log = logging.getLogger(__name__)


@dataclass
class AnalystResult:
    answer: str
    docs: List[Any]
    standalone_question: str
    latency_seconds: float
    sources: List[str] = field(default_factory=list)

    def metadata(self) -> Dict[str, Any]:
        return {
            "latency_seconds": round(self.latency_seconds, 2),
            "num_docs": len(self.docs),
            "sources": self.sources,
            "standalone_question": self.standalone_question,
        }


class AnalystPipeline:
    def __init__(
        self,
        retriever: Any,
        answer_llm: Any,
        fast_llm: Any,
        *,
        memory: ConversationMemory | None = None,
        eval_buffer: EvalBuffer | None = None,
        context_docs: int = 8,
        max_context_chars: int = 12000,
    ) -> None:
        self.retriever = retriever
        self.answer_llm = answer_llm
        self.fast_llm = fast_llm
        self.memory = memory or ConversationMemory()
        self.eval_buffer = eval_buffer or EvalBuffer()
        self.context_docs = context_docs
        self.max_context_chars = max_context_chars

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "AnalystPipeline":
        from .models import build_fast_llm, build_reasoning_llm
        from .retrieval import build_retriever

        s = settings or get_settings()
        configure_tracing()
        fast = build_fast_llm(s)
        return cls(
            retriever=build_retriever(s),
            answer_llm=build_reasoning_llm(s),
            fast_llm=fast,
            memory=ConversationMemory(history_turns=s.memory_turns),
            context_docs=s.answer_context_docs,
            max_context_chars=s.max_context_chars,
        )

    # ------------------------------------------------------------------ #
    def _prepare(self, query: str, thread_id: str):
        history = self.memory.history_text(thread_id)
        standalone = generation.rephrase_question(self.fast_llm, query, history)
        docs = self.retriever.retrieve(standalone)[: self.context_docs]
        return standalone, docs

    def ask(self, query: str, thread_id: str = "default") -> AnalystResult:
        """Answer one question and return the full result."""
        start = time.time()
        standalone, docs = self._prepare(query, thread_id)
        answer = generation.generate_answer(self.answer_llm, standalone, docs, self.max_context_chars)
        return self._finish(query, thread_id, standalone, docs, answer, start)

    def stream(self, query: str, thread_id: str = "default") -> Iterator[Dict[str, Any]]:
        """Yield progress events: ``status``, ``token``, ``complete`` or ``error``."""
        start = time.time()
        try:
            yield {"type": "status", "content": "Analyzing your question..."}
            history = self.memory.history_text(thread_id)
            if history:
                yield {"type": "status", "content": "Using conversation context..."}
            standalone = generation.rephrase_question(self.fast_llm, query, history)

            yield {"type": "status", "content": "Searching 10-K filings..."}
            docs = self.retriever.retrieve(standalone)[: self.context_docs]
            if not docs:
                yield {"type": "error", "content": generation.NO_DOCS_MESSAGE}
                return
            yield {"type": "status", "content": f"Found {len(docs)} relevant passages. Writing the analysis..."}

            parts: List[str] = []
            for token in generation.stream_answer(self.answer_llm, standalone, docs, self.max_context_chars):
                parts.append(token)
                yield {"type": "token", "content": token}

            result = self._finish(query, thread_id, standalone, docs, "".join(parts), start)
            yield {"type": "complete", "metadata": result.metadata()}
        except Exception as exc:  # surface the failure to the client instead of dropping the stream
            log.exception("Streaming failed")
            yield {"type": "error", "content": f"{type(exc).__name__}: {exc}"}

    # ------------------------------------------------------------------ #
    def _finish(self, query, thread_id, standalone, docs, answer, start) -> AnalystResult:
        if docs and answer:
            self.memory.add(thread_id, query, answer)
            self.eval_buffer.capture(standalone, answer, docs)
        return AnalystResult(
            answer=answer,
            docs=docs,
            standalone_question=standalone,
            latency_seconds=time.time() - start,
            sources=generation.unique_sources(docs),
        )
