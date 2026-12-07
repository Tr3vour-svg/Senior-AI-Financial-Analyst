"""Step 3: AI enrichment. Each chunk gets a short analyst summary for retrieval.

Progress is checkpointed to a JSONL file every few chunks, so an interrupted run
(rate limit, closed laptop) resumes where it stopped instead of paying for the
LLM calls again.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

log = logging.getLogger(__name__)

SUMMARY_PROMPT = """You are a senior financial analyst. Create a searchable index for this 10-K data.
Identify: 1) Entity, 2) Metrics (Revenue/Growth), 3) Key Risks.
Concise output (max 200 words).

DATA: {data}"""

MAX_LLM_INPUT_CHARS = 8000   # token-safety cap on what is sent to the LLM
MAX_CONTENT_CHARS = 3000     # original text kept in the document
CHECKPOINT_EVERY = 5
FALLBACK_SUMMARY = "Summary generation failed for this section."


@dataclass
class EnrichedChunk:
    """A document ready for indexing (same shape as LangChain's Document)."""

    page_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def chunks_signature(chunks: Sequence) -> str:
    """Fingerprint of a chunk set; detects changes even when the count is equal."""
    sample = "".join(str(c)[:100] for c in chunks[:20])
    return hashlib.md5(f"{len(chunks)}-{sample}".encode()).hexdigest()  # noqa: S324 (not security)


def extract_structured_data(element: Any) -> Dict[str, Optional[str]]:
    """Pull text, table HTML and image description out of an element."""
    data: Dict[str, Optional[str]] = {"text": str(element), "table_html": None}
    kind = type(element).__name__
    meta = getattr(element, "metadata", None)
    if "Table" in kind:
        data["table_html"] = getattr(meta, "text_as_html", None)
    elif "Image" in kind:
        narrative = getattr(meta, "text_as_narrative", "")
        if narrative:
            data["text"] += f"\nDescription: {narrative}"
    return data


def build_enriched_chunk(element: Any, summary: str) -> EnrichedChunk:
    """Combine summary + original text into the searchable document."""
    data = extract_structured_data(element)
    meta = getattr(element, "metadata", None)
    return EnrichedChunk(
        page_content=f"[AI SUMMARY]: {summary}\n\n[CONTENT]: {data['text'][:MAX_CONTENT_CHARS]}",
        metadata={
            "source": getattr(meta, "filename", None) or "Unknown",
            "page": getattr(meta, "page_number", None) or "Unknown",
            "has_table": data["table_html"] is not None,
            "summary": summary,
        },
    )


# --- checkpoint (JSONL) ----------------------------------------------------- #
def load_checkpoint(path: Path, signature: str) -> List[EnrichedChunk]:
    """Return previously enriched chunks if the checkpoint matches ``signature``."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        header = json.loads(fh.readline() or "{}")
        if header.get("signature") != signature:
            log.warning("Checkpoint signature mismatch; input changed, starting over.")
            return []
        return [EnrichedChunk(**json.loads(line)) for line in fh if line.strip()]


def save_checkpoint(path: Path, signature: str, docs: Sequence[EnrichedChunk]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({"signature": signature}) + "\n")
        for doc in docs:
            fh.write(json.dumps(asdict(doc)) + "\n")
    tmp.replace(path)  # atomic: a crash never leaves a half-written file


def enrich_chunks(chunks: Sequence, llm: Any, checkpoint_path: Path, force: bool = False) -> List[EnrichedChunk]:
    """Summarise every chunk with ``llm``, resuming from the checkpoint."""
    signature = chunks_signature(chunks)
    checkpoint_path = Path(checkpoint_path)
    if force and checkpoint_path.exists():
        checkpoint_path.unlink()

    docs = load_checkpoint(checkpoint_path, signature)
    if len(docs) >= len(chunks):
        log.info("Full checkpoint valid: %d chunks (no LLM cost).", len(docs))
        return docs[: len(chunks)]
    if docs:
        log.info("Resuming enrichment at chunk %d/%d", len(docs), len(chunks))

    for i in range(len(docs), len(chunks)):
        element = chunks[i]
        data = extract_structured_data(element)
        context = data["text"]
        if data["table_html"]:
            context = f"TABLE (HTML):\n{data['table_html']}\n\nTEXT:\n{context}"
        try:
            summary = llm.invoke(SUMMARY_PROMPT.format(data=context[:MAX_LLM_INPUT_CHARS])).content
        except Exception as exc:
            log.warning("Chunk %d failed (%s); using fallback summary.", i, exc)
            summary = FALLBACK_SUMMARY
        docs.append(build_enriched_chunk(element, summary))
        if (i + 1) % CHECKPOINT_EVERY == 0 or i + 1 == len(chunks):
            save_checkpoint(checkpoint_path, signature, docs)
            log.info("Enriched %d/%d chunks", i + 1, len(chunks))
    return docs
