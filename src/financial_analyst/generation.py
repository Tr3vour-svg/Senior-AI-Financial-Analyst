"""Answer generation: prompt construction, context formatting, streaming.

The prompt builders are plain functions (no LangChain objects) so they can be
tested without any model or network access.
"""
from __future__ import annotations

import logging
from typing import Any, Iterator, List, Sequence

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a world-class Financial AI Analyst (Senior Level).

YOUR ASSETS:
- Highly accurate excerpts from 10-K annual filings (FY2025), each tagged with its source file and page.
- AI-written summaries of each excerpt, and a flag when the excerpt contains a financial table.

TASK:
Analyze the provided context to answer the user's question.
Use step-by-step reasoning: first identify the relevant figures, then compare or calculate, then conclude.

RULES:
- CITE: cite [Source, Page] for every number or factual claim.
- INTEGRITY: use only the provided context. If a requested metric is not in the context, say so plainly instead of guessing.
- COMPARISONS: when asked to compare, give a side-by-side breakdown and calculate percentage differences when the data allows.
- TABLES: where an excerpt is flagged as containing a table, treat its numbers as the most reliable source.
- UNITS: state units and fiscal periods (e.g. "$ billions, FY2025") with every figure.
"""

COMPARISON_WORDS = ("compare", " vs", "versus", "difference", "relative to", "better than")

COMPARISON_INSTRUCTION = (
    "This is a COMPARISON. Provide a side-by-side analysis and calculate % differences if the data allows."
)
STANDARD_INSTRUCTION = "Provide a direct answer focused on fiscal accuracy and precise citations."

REPHRASE_PROMPT = """Given the chat history and a follow-up question, rewrite the follow-up as a
STANDALONE question that contains all the context needed to understand it
(company names, fiscal years, metrics). If it is already standalone, return it unchanged.
Return only the question.

Chat history:
{history}

Follow-up question: {question}

Standalone question:"""


def is_comparison(query: str) -> bool:
    q = f" {query.lower()}"
    return any(word in q for word in COMPARISON_WORDS)


def format_source(doc: Any) -> str:
    meta = doc.metadata or {}
    return f"{meta.get('source', 'Unknown')}, Page {meta.get('page', 'N/A')}"


def format_context(docs: Sequence[Any], max_chars: int = 12000) -> str:
    """Render retrieved chunks as a numbered, cited context block."""
    parts: List[str] = []
    used = 0
    for i, doc in enumerate(docs, start=1):
        meta = doc.metadata or {}
        header = f"[{i}] Source: {format_source(doc)}"
        if meta.get("has_table"):
            header += " | contains table"
        block = f"{header}\n{doc.page_content}"
        if used + len(block) > max_chars and parts:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)


def unique_sources(docs: Sequence[Any]) -> List[str]:
    """Distinct ``file (page)`` strings, in retrieval order."""
    seen, out = set(), []
    for doc in docs:
        meta = doc.metadata or {}
        label = f"{meta.get('source', 'Unknown')} (p. {meta.get('page', 'N/A')})"
        if label not in seen:
            seen.add(label)
            out.append(label)
    return out


def build_messages(query: str, docs: Sequence[Any], max_chars: int = 12000) -> List[dict]:
    """OpenAI-style chat messages for the answer model.

    Plain role/content dicts are used on purpose: retrieved filing text is
    untrusted and may contain ``{braces}``, which must never be interpreted as
    template placeholders (as it would be with a ChatPromptTemplate).
    """
    instruction = COMPARISON_INSTRUCTION if is_comparison(query) else STANDARD_INSTRUCTION
    user = (
        f"QUESTION: {query}\n\n"
        f"--- RETRIEVED CONTEXT ---\n{format_context(docs, max_chars)}\n\n"
        f"INSTRUCTIONS:\n{instruction}\n\n"
        "FINAL ANALYTICAL ANSWER:"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def rephrase_question(llm: Any, question: str, history: str | None) -> str:
    """Make a follow-up question standalone using the chat history."""
    if not history:
        return question
    try:
        reply = llm.invoke(REPHRASE_PROMPT.format(history=history, question=question)).content
        return reply.strip().strip('"') or question
    except Exception as exc:
        log.warning("Rephrasing failed (%s); using the original question.", exc)
        return question


NO_DOCS_MESSAGE = "I couldn't find relevant information in the indexed 10-K filings to answer that question."


def generate_answer(llm: Any, query: str, docs: Sequence[Any], max_chars: int = 12000) -> str:
    if not docs:
        return NO_DOCS_MESSAGE
    return llm.invoke(build_messages(query, docs, max_chars)).content


def stream_answer(llm: Any, query: str, docs: Sequence[Any], max_chars: int = 12000) -> Iterator[str]:
    """Yield answer tokens as the model produces them."""
    if not docs:
        yield NO_DOCS_MESSAGE
        return
    for chunk in llm.stream(build_messages(query, docs, max_chars)):
        token = getattr(chunk, "content", "")
        if token:
            yield token
