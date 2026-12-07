from types import SimpleNamespace

from conftest import FakeLLM
from financial_analyst.ingestion import enrichment as e


class Table:
    def __init__(self, text, html="<table>1</table>", filename="A.pdf", page=3):
        self._t = text
        self.metadata = SimpleNamespace(text_as_html=html, filename=filename, page_number=page)

    def __str__(self):
        return self._t


class CompositeElement(Table):
    def __init__(self, text, filename="A.pdf", page=1):
        super().__init__(text, html=None, filename=filename, page=page)


def test_signature_changes_with_content_and_count():
    a = [CompositeElement("alpha"), CompositeElement("beta")]
    assert e.chunks_signature(a) == e.chunks_signature(list(a))
    assert e.chunks_signature(a) != e.chunks_signature([CompositeElement("alpha")])
    assert e.chunks_signature(a) != e.chunks_signature([CompositeElement("gamma"), CompositeElement("beta")])


def test_extract_structured_data_table_vs_text():
    assert e.extract_structured_data(Table("t"))["table_html"] == "<table>1</table>"
    assert e.extract_structured_data(CompositeElement("t"))["table_html"] is None


def test_build_enriched_chunk_metadata_and_truncation():
    doc = e.build_enriched_chunk(Table("x" * 5000), "sum")
    assert doc.metadata == {"source": "A.pdf", "page": 3, "has_table": True, "summary": "sum"}
    assert doc.page_content.startswith("[AI SUMMARY]: sum\n\n[CONTENT]: ")
    assert len(doc.page_content) < 3100


def test_checkpoint_roundtrip_and_signature_mismatch(tmp_path):
    path = tmp_path / "ck.jsonl"
    docs = [e.EnrichedChunk("p", {"source": "A.pdf", "page": 1})]
    e.save_checkpoint(path, "sig1", docs)
    assert e.load_checkpoint(path, "sig1") == docs
    assert e.load_checkpoint(path, "other") == []
    assert e.load_checkpoint(tmp_path / "missing.jsonl", "sig1") == []


def test_enrich_chunks_resumes_without_repeating_llm_calls(tmp_path):
    chunks = [CompositeElement(f"chunk {i}") for i in range(7)]
    path = tmp_path / "ck.jsonl"

    llm = FakeLLM(reply="S")
    first = e.enrich_chunks(chunks, llm, path)
    assert len(first) == 7 and len(llm.calls) == 7

    llm2 = FakeLLM(reply="S")
    again = e.enrich_chunks(chunks, llm2, path)
    assert again == first and llm2.calls == []  # fully cached


def test_enrich_partial_checkpoint_continues(tmp_path):
    chunks = [CompositeElement(f"chunk {i}") for i in range(6)]
    path = tmp_path / "ck.jsonl"
    sig = e.chunks_signature(chunks)
    e.save_checkpoint(path, sig, [e.build_enriched_chunk(c, "old") for c in chunks[:5]])
    llm = FakeLLM(reply="new")
    docs = e.enrich_chunks(chunks, llm, path)
    assert len(llm.calls) == 1
    assert [d.metadata["summary"] for d in docs] == ["old"] * 5 + ["new"]


def test_llm_failure_uses_fallback_summary(tmp_path):
    docs = e.enrich_chunks([CompositeElement("x")], FakeLLM(fail=True), tmp_path / "ck.jsonl")
    assert docs[0].metadata["summary"] == e.FALLBACK_SUMMARY


def test_force_discards_checkpoint(tmp_path):
    chunks = [CompositeElement("x")]
    path = tmp_path / "ck.jsonl"
    e.enrich_chunks(chunks, FakeLLM(reply="a"), path)
    llm = FakeLLM(reply="b")
    out = e.enrich_chunks(chunks, llm, path, force=True)
    assert len(llm.calls) == 1 and out[0].metadata["summary"] == "b"
