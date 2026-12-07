import pytest

from conftest import make_doc
from financial_analyst.evaluation import EvalBuffer, prepare_ragas_rows, summarize_scores


def test_capture_skips_empty_docs_and_stores_contexts():
    buf = EvalBuffer()
    buf.capture("q", "a", [])
    assert len(buf) == 0
    buf.capture("q", "a", [make_doc(f"c{i}") for i in range(8)], ground_truth="gt")
    sample = buf.samples()[0]
    assert sample["contexts"] == ["c0", "c1", "c2", "c3", "c4"]
    assert sample["ground_truth"] == "gt"


def test_buffer_bounded_and_reset():
    buf = EvalBuffer(max_samples=3)
    for i in range(5):
        buf.capture(f"q{i}", "a", [make_doc()])
    assert [s["question"] for s in buf.samples()] == ["q2", "q3", "q4"]
    assert buf.reset() == 3 and len(buf) == 0


def test_prepare_rows_accepts_alternate_column_names():
    rows = prepare_ragas_rows([{"user_input": "q", "response": "a", "retrieved_contexts": ["c"]}])
    assert rows == [{"question": "q", "answer": "a", "contexts": ["c"]}]


def test_summarize_scores_handles_nan_and_low_scores():
    rows = [
        {"question": "good", "faithfulness": 0.9, "answer_relevancy": 0.8},
        {"question": "bad", "faithfulness": 0.2, "answer_relevancy": float("nan")},
    ]
    s = summarize_scores(rows)
    assert s["faithfulness"]["mean"] == pytest.approx(0.55)
    assert s["faithfulness"]["low_scoring"] == ["bad"]
    assert s["answer_relevancy"]["valid"] == 1


def test_summarize_with_no_scores():
    assert summarize_scores([{"question": "q"}])["faithfulness"] == {"valid": 0, "total": 1}
