"""Answer-quality evaluation with RAGAS (faithfulness and answer relevancy)."""
from __future__ import annotations

import csv
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .config import OPENROUTER_BASE_URL, Settings, get_settings, require_key

log = logging.getLogger(__name__)

METRICS = ("faithfulness", "answer_relevancy")
LOW_SCORE_THRESHOLD = 0.5


class EvalBuffer:
    """Thread-safe store of question/answer/context samples for later scoring."""

    def __init__(self, max_samples: int = 500) -> None:
        self.max_samples = max_samples
        self._samples: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    def capture(
        self,
        question: str,
        answer: str,
        docs: Sequence[Any],
        *,
        ground_truth: Optional[str] = None,
        context_docs: int = 5,
    ) -> None:
        if not docs:
            return
        sample: Dict[str, Any] = {
            "question": question,
            "answer": answer,
            "contexts": [d.page_content for d in docs[:context_docs]],
        }
        if ground_truth:
            sample["ground_truth"] = ground_truth
        with self._lock:
            self._samples.append(sample)
            if len(self._samples) > self.max_samples:
                self._samples = self._samples[-self.max_samples :]

    def samples(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._samples)

    def reset(self) -> int:
        with self._lock:
            n = len(self._samples)
            self._samples = []
            return n

    def __len__(self) -> int:
        with self._lock:
            return len(self._samples)


def prepare_ragas_rows(samples: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalise captured samples to the column names RAGAS expects."""
    return [
        {
            "question": s.get("question", s.get("user_input", "")),
            "answer": s.get("answer", s.get("response", "")),
            "contexts": s.get("contexts", s.get("retrieved_contexts", [])),
        }
        for s in samples
    ]


def summarize_scores(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Mean/min/max per metric plus the questions scoring under the threshold."""
    summary: Dict[str, Dict[str, Any]] = {}
    for metric in METRICS:
        scored = [(r["question"], r[metric]) for r in rows if r.get(metric) is not None and r[metric] == r[metric]]
        if not scored:
            summary[metric] = {"valid": 0, "total": len(rows)}
            continue
        values = [v for _, v in scored]
        summary[metric] = {
            "mean": sum(values) / len(values),
            "min": min(values),
            "max": max(values),
            "valid": len(values),
            "total": len(rows),
            "low_scoring": [q for q, v in scored if v < LOW_SCORE_THRESHOLD],
        }
    return summary


def run_ragas(
    samples: Sequence[Dict[str, Any]],
    settings: Settings | None = None,
    output_csv: Path | None = Path("ragas_evaluation_results.csv"),
) -> List[Dict[str, Any]]:
    """Score ``samples`` with RAGAS using GPT-4o (via OpenRouter) as the judge."""
    if not samples:
        raise ValueError("No evaluation samples captured. Ask some questions first.")

    from datasets import Dataset
    from langchain_openai import ChatOpenAI
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import answer_relevancy, faithfulness

    from .models import build_embeddings

    s = settings or get_settings()
    judge = ChatOpenAI(
        model=s.reasoning_model,
        api_key=require_key(s.openrouter_api_key, "OPENROUTER_API_KEY"),
        base_url=OPENROUTER_BASE_URL,
        temperature=0,
    )
    dataset = Dataset.from_list(prepare_ragas_rows(samples))
    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy],
        llm=LangchainLLMWrapper(judge),
        embeddings=LangchainEmbeddingsWrapper(build_embeddings(s)),
        raise_exceptions=False,
    )
    frame = result.to_pandas()
    frame["question"] = dataset["question"]
    rows = frame.to_dict(orient="records")

    if output_csv:
        with open(output_csv, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        log.info("Saved RAGAS results to %s", output_csv)
    return rows
