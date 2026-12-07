#!/usr/bin/env python
"""Interactive command-line analyst (replaces the notebook's input() loop).

    python scripts/chat.py
"""
import logging
import uuid
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from financial_analyst.pipeline import AnalystPipeline


def main() -> int:
    logging.basicConfig(level=logging.WARNING)
    pipeline = AnalystPipeline.from_settings()
    thread_id = str(uuid.uuid4())
    print("Financial Analyst ready. Type 'exit' to quit, 'new' for a fresh conversation.\n")
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not query:
            continue
        if query.lower() in {"exit", "quit", "bye"}:
            break
        if query.lower() == "new":
            thread_id = str(uuid.uuid4())
            print("Started a new conversation.\n")
            continue
        result = pipeline.ask(query, thread_id)
        print(f"\nAnalyst: {result.answer}\n")
        print(f"[{result.latency_seconds:.1f}s | {len(result.docs)} passages | {', '.join(result.sources[:4])}]\n")
    print(f"Session ended. {len(pipeline.eval_buffer)} samples captured.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
