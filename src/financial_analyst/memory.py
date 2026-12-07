"""Per-thread conversation memory (replaces the notebook's global deque)."""
from __future__ import annotations

import threading
from collections import OrderedDict, deque
from typing import Deque, Dict, List, Optional


class ConversationMemory:
    """Keeps the last few exchanges for each ``thread_id``.

    Thread-safe, and bounded in both turns per thread and number of threads so a
    long-running server cannot grow without limit.
    """

    def __init__(self, max_turns: int = 10, history_turns: int = 3, max_threads: int = 1000) -> None:
        self.max_turns = max_turns
        self.history_turns = history_turns
        self.max_threads = max_threads
        self._threads: "OrderedDict[str, Deque[Dict[str, str]]]" = OrderedDict()
        self._lock = threading.Lock()

    def add(self, thread_id: str, user: str, assistant: str) -> None:
        with self._lock:
            turns = self._threads.get(thread_id)
            if turns is None:
                turns = deque(maxlen=self.max_turns)
                self._threads[thread_id] = turns
            turns.append({"user": user, "assistant": assistant})
            self._threads.move_to_end(thread_id)
            while len(self._threads) > self.max_threads:
                self._threads.popitem(last=False)

    def history_text(self, thread_id: str, assistant_chars: int = 400) -> Optional[str]:
        """The last few exchanges as text for the rephrasing prompt."""
        with self._lock:
            turns = list(self._threads.get(thread_id, []))[-self.history_turns :]
        if not turns:
            return None
        lines = []
        for t in turns:
            answer = t["assistant"]
            if len(answer) > assistant_chars:
                answer = answer[:assistant_chars] + "..."
            lines.append(f"User: {t['user']}\nAssistant: {answer}")
        return "\n".join(lines)

    def messages(self, thread_id: str) -> List[Dict[str, str]]:
        """Full conversation as chat-style messages."""
        with self._lock:
            turns = list(self._threads.get(thread_id, []))
        out: List[Dict[str, str]] = []
        for t in turns:
            out.append({"role": "user", "content": t["user"]})
            out.append({"role": "assistant", "content": t["assistant"]})
        return out

    def clear(self, thread_id: str) -> bool:
        with self._lock:
            return self._threads.pop(thread_id, None) is not None
