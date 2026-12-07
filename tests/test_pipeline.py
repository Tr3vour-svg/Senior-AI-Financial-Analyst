from conftest import FakeLLM, FakeRetriever, make_doc
from financial_analyst import generation
from financial_analyst.pipeline import AnalystPipeline


def make_pipeline(docs, answer_llm=None, fast_llm=None):
    return AnalystPipeline(
        FakeRetriever(docs), answer_llm or FakeLLM(reply="Nvidia grew 114%."), fast_llm or FakeLLM(reply="standalone q"),
        context_docs=2,
    )


def test_ask_returns_answer_sources_and_limits_context(docs):
    p = make_pipeline(docs)
    result = p.ask("What was Nvidia growth?", "t1")
    assert result.answer == "Nvidia grew 114%."
    assert len(result.docs) == 2
    assert result.sources == ["NVIDIA_2025.pdf (p. 40)", "TSMC_2025.pdf (p. 12)"]
    assert result.metadata()["num_docs"] == 2


def test_followup_is_rephrased_using_history(docs):
    fast = FakeLLM(reply="What was Nvidia data center growth in 2025?")
    p = make_pipeline(docs, fast_llm=fast)
    p.ask("What is Nvidia's main revenue source?", "t1")        # no history -> no rephrase call
    assert fast.calls == []
    p.ask("and its growth?", "t1")                              # history exists -> rephrased
    assert len(fast.calls) == 1
    assert p.retriever.queries[-1] == "What was Nvidia data center growth in 2025?"
    assert p.eval_buffer.samples()[-1]["question"] == "What was Nvidia data center growth in 2025?"


def test_threads_do_not_share_history(docs):
    fast = FakeLLM(reply="x")
    p = make_pipeline(docs, fast_llm=fast)
    p.ask("q1", "a")
    p.ask("q2", "b")
    assert fast.calls == []


def test_no_documents_gives_message_and_is_not_remembered():
    p = make_pipeline([])
    result = p.ask("anything", "t")
    assert result.answer == generation.NO_DOCS_MESSAGE
    assert p.memory.messages("t") == [] and len(p.eval_buffer) == 0


def test_stream_event_sequence(docs):
    p = make_pipeline(docs, answer_llm=FakeLLM(tokens=["Hello ", "world"]))
    events = list(p.stream("q", "t"))
    types = [e["type"] for e in events]
    assert types[-1] == "complete"
    assert [e["content"] for e in events if e["type"] == "token"] == ["Hello ", "world"]
    assert events[-1]["metadata"]["num_docs"] == 2
    assert p.memory.messages("t")[1]["content"] == "Hello world"


def test_stream_reports_empty_retrieval_and_failures(docs):
    assert list(make_pipeline([]).stream("q", "t"))[-1]["type"] == "error"

    class Broken(FakeRetriever):
        def retrieve(self, query):
            raise RuntimeError("pinecone down")

    p = make_pipeline(docs)
    p.retriever = Broken(docs)
    last = list(p.stream("q", "t"))[-1]
    assert last["type"] == "error" and "pinecone down" in last["content"]
