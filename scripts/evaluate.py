#!/usr/bin/env python
"""Score answers with RAGAS (faithfulness, answer relevancy).

Questions come from a text file (one per line) or the built-in sample set.

    python scripts/evaluate.py
    python scripts/evaluate.py --questions my_questions.txt --output results.csv
"""
import argparse
import logging
from pathlib import Path
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from financial_analyst.evaluation import run_ragas, summarize_scores
from financial_analyst.pipeline import AnalystPipeline

DEFAULT_QUESTIONS = [
    "What risk factors did Broadcom list regarding dependence on a limited number of customers?",
    "What was Microsoft's total property and equipment for data centers in FY2025?",
    "Map the supply chain dependencies between ASML, TSMC and NVIDIA.",
    "Compare Meta's and Alphabet's capital expenditures in FY2025.",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, help="Text file with one question per line")
    parser.add_argument("--output", type=Path, default=Path("ragas_evaluation_results.csv"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    questions = (
        [q.strip() for q in args.questions.read_text(encoding="utf-8").splitlines() if q.strip()]
        if args.questions
        else DEFAULT_QUESTIONS
    )
    pipeline = AnalystPipeline.from_settings()
    for i, q in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {q}")
        pipeline.ask(q, thread_id=f"eval-{i}")  # separate thread so questions don't influence each other

    rows = run_ragas(pipeline.eval_buffer.samples(), output_csv=args.output)
    for metric, stats in summarize_scores(rows).items():
        if stats["valid"]:
            print(f"{metric}: mean {stats['mean']:.3f} (min {stats['min']:.3f}, max {stats['max']:.3f}) "
                  f"on {stats['valid']}/{stats['total']} samples")
            for q in stats["low_scoring"]:
                print(f"   low score: {q[:90]}")
        else:
            print(f"{metric}: no valid scores")
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
