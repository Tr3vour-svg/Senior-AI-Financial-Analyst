"""Small HTTP client for the backend (no Streamlit imports, so it is unit tested)."""
from __future__ import annotations

import json
from typing import Any, Dict, Iterable, Iterator, Optional

import requests

CONNECT_TIMEOUT = 10
READ_TIMEOUT = 180


def parse_ndjson(lines: Iterable[Optional[str]]) -> Iterator[Dict[str, Any]]:
    """Turn newline-delimited JSON lines into event dicts.

    Blank lines are skipped. A malformed line becomes an ``error`` event instead
    of crashing the UI mid-answer.
    """
    for line in lines:
        if not line or not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            yield {"type": "error", "content": "Received a malformed response from the backend."}
            continue
        if isinstance(event, dict):
            yield event


def stream_analysis(api_url: str, query: str, thread_id: str, session: Any = requests) -> Iterator[Dict[str, Any]]:
    """POST a question and yield events as the backend streams them."""
    with session.post(
        f"{api_url}/analyze/stream",
        json={"query": query, "thread_id": thread_id},
        stream=True,
        timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
    ) as response:
        response.raise_for_status()
        yield from parse_ndjson(response.iter_lines(decode_unicode=True))


def check_health(api_url: str, session: Any = requests) -> Dict[str, Any]:
    """Backend health, or ``{"retriever_ready": False, "error": ...}`` if unreachable."""
    try:
        response = session.get(f"{api_url}/health", timeout=5)
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        return {"retriever_ready": False, "error": f"{type(exc).__name__}: {exc}"}


def clear_conversation(api_url: str, thread_id: str, session: Any = requests) -> bool:
    """Forget a conversation on the server. Returns True if it was cleared."""
    try:
        response = session.delete(f"{api_url}/conversation/{thread_id}", timeout=5)
        return response.ok
    except Exception:
        return False
