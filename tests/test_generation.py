from conftest import FakeLLM, make_doc
from financial_analyst import generation as g


def test_is_comparison():
    assert g.is_comparison("Compare Meta and Alphabet capex")
    assert g.is_comparison("Nvidia vs AMD revenue")
    assert g.is_comparison("What is the difference in margins?")
    assert not g.is_comparison("What was Apple's revenue?")


def test_format_context_numbers_cites_and_flags_tables(docs):
    text = g.format_context(docs)
    assert "[1] Source: NVIDIA_2025.pdf, Page 40 | contains table" in text
    assert "[2] Source: TSMC_2025.pdf, Page 12" in text
    assert "contains table" not in text.split("[2]")[1]


def test_format_context_respects_limit_but_keeps_first_chunk():
    big = [make_doc("x" * 500, page=i) for i in range(10)]
    out = g.format_context(big, max_chars=1200)
    assert out.count("Source:") < 10
    assert g.format_context([make_doc("y" * 5000)], max_chars=100).startswith("[1]")


def test_unique_sources_order_and_dedupe():
    docs = [make_doc(source="A.pdf", page=1), make_doc(source="B.pdf", page=2), make_doc(source="A.pdf", page=1)]
    assert g.unique_sources(docs) == ["A.pdf (p. 1)", "B.pdf (p. 2)"]


def test_build_messages_standard_vs_comparison(docs):
    standard = g.build_messages("What was Nvidia revenue?", docs)
    assert standard[0]["role"] == "system" and "CITE" in standard[0]["content"]
    assert standard[1]["role"] == "user" and g.STANDARD_INSTRUCTION in standard[1]["content"]
    comparison = g.build_messages("Compare Nvidia and TSMC", docs)
    assert g.COMPARISON_INSTRUCTION in comparison[1]["content"]
    assert "QUESTION: Compare Nvidia and TSMC" in comparison[1]["content"]


def test_prompt_has_no_unescaped_braces_problem(docs):
    # Context containing braces must not break (we use plain strings, not templates).
    docs[0].page_content = "value {x} and {{y}}"
    messages = g.build_messages("q", docs)
    assert "{x}" in messages[1]["content"]


def test_generate_answer_uses_llm_and_handles_empty(docs):
    llm = FakeLLM(reply="The answer.")
    assert g.generate_answer(llm, "q", docs) == "The answer."
    assert llm.calls and llm.calls[0][0]["role"] == "system"
    assert g.generate_answer(llm, "q", []) == g.NO_DOCS_MESSAGE


def test_stream_answer_yields_tokens(docs):
    assert list(g.stream_answer(FakeLLM(tokens=["a", "", "b"]), "q", docs)) == ["a", "b"]
    assert list(g.stream_answer(FakeLLM(), "q", [])) == [g.NO_DOCS_MESSAGE]


def test_rephrase_skips_llm_without_history_and_survives_errors():
    llm = FakeLLM(reply='"What was Nvidia data center growth in 2025?"')
    assert g.rephrase_question(llm, "and growth?", None) == "and growth?"
    assert llm.calls == []
    assert g.rephrase_question(llm, "and growth?", "User: Nvidia?") == "What was Nvidia data center growth in 2025?"
    assert g.rephrase_question(FakeLLM(fail=True), "and growth?", "history") == "and growth?"
