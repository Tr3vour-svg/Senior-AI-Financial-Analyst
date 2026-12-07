import pytest

from conftest import FakeLLM, make_doc
from financial_analyst.retrieval import (
    HybridRetriever,
    dedupe_docs,
    hybrid_scale,
    merge_ranked_lists,
    parse_query_variants,
)


def test_hybrid_scale_weights_dense_and_sparse():
    dense, sparse = hybrid_scale([1.0, 2.0], {"indices": [3, 9], "values": [1.0, 0.5]}, alpha=0.7)
    assert dense == pytest.approx([0.7, 1.4])
    assert sparse["indices"] == [3, 9]
    assert sparse["values"] == pytest.approx([0.3, 0.15])


@pytest.mark.parametrize("alpha", [-0.1, 1.1])
def test_hybrid_scale_rejects_bad_alpha(alpha):
    with pytest.raises(ValueError):
        hybrid_scale([1.0], {"indices": [1], "values": [1.0]}, alpha)


def test_hybrid_scale_extremes():
    dense, sparse = hybrid_scale([2.0], {"indices": [1], "values": [4.0]}, alpha=1.0)
    assert dense == [2.0] and sparse["values"] == [0.0]
    dense, sparse = hybrid_scale([2.0], {"indices": [1], "values": [4.0]}, alpha=0.0)
    assert dense == [0.0] and sparse["values"] == [4.0]


def test_dedupe_keeps_first_and_order():
    a, b = make_doc("same text", page=1), make_doc("same text", page=1)
    c = make_doc("other", page=2)
    assert dedupe_docs([a, b, c]) == [a, c]


def test_rrf_prefers_docs_found_by_several_queries():
    shared, only_a, only_b = make_doc("shared", page=1), make_doc("only a", page=2), make_doc("only b", page=3)
    fused = merge_ranked_lists([[only_a, shared], [only_b, shared]])
    assert fused[0] is shared
    assert set(map(id, fused)) == {id(shared), id(only_a), id(only_b)}


def test_rrf_empty():
    assert merge_ranked_lists([]) == []
    assert merge_ranked_lists([[], []]) == []


def test_parse_query_variants_cleans_bullets_and_limits():
    text = "1. first query\n- second query\n\n* third query\n4) fourth query"
    assert parse_query_variants(text, 3) == ["first query", "second query", "third query"]


def test_parse_query_variants_drops_duplicates():
    assert parse_query_variants("a\na\nb", 5) == ["a", "b"]


class StubRetriever(HybridRetriever):
    """HybridRetriever with the Pinecone call replaced."""

    def __init__(self, results_by_query, **kwargs):
        super().__init__(index=None, embeddings=None, sparse_encoder=None, namespace="ns", **kwargs)
        self.results_by_query = results_by_query
        self.searched = []

    def search(self, query):
        self.searched.append(query)
        return self.results_by_query.get(query, [])


def test_retrieve_without_llm_searches_once():
    d = make_doc("x")
    r = StubRetriever({"q": [d]})
    assert r.retrieve("q") == [d]
    assert r.searched == ["q"]


def test_retrieve_expands_queries_and_fuses():
    d1, d2 = make_doc("one", page=1), make_doc("two", page=2)
    r = StubRetriever(
        {"q": [d1], "variant a": [d2, d1]},
        query_llm=FakeLLM(reply="variant a"),
        multi_query_count=3,
    )
    out = r.retrieve("q")
    assert sorted(r.searched) == ["q", "variant a"]
    assert out[0] is d1  # appears in both lists


def test_expansion_failure_falls_back_to_original_query():
    r = StubRetriever({"q": [make_doc("x")]}, query_llm=FakeLLM(fail=True))
    assert r.expand_query("q") == ["q"]
    assert len(r.retrieve("q")) == 1


def test_reranker_is_applied_and_its_failure_is_tolerated():
    d1, d2 = make_doc("one", page=1), make_doc("two", page=2)
    r = StubRetriever({"q": [d1, d2]}, reranker=lambda q, docs: list(reversed(docs)))
    assert r.retrieve("q") == [d2, d1]

    def boom(q, docs):
        raise RuntimeError("rerank down")

    r = StubRetriever({"q": [d1, d2]}, reranker=boom)
    assert r.retrieve("q") == [d1, d2]


def test_document_conversion_handles_objects_and_dicts():
    pytest.importorskip("langchain_core")
    from types import SimpleNamespace

    r = StubRetriever({})
    obj = r._document(SimpleNamespace(metadata={"text": "hello", "source": "A"}, score=0.9))
    assert obj.page_content == "hello" and obj.metadata == {"source": "A", "score": 0.9}
    dct = r._document({"metadata": {"text": "hi"}, "score": 0.1})
    assert dct.page_content == "hi" and dct.metadata["score"] == 0.1
    empty = r._document(SimpleNamespace(metadata=None, score=None))
    assert empty.page_content == ""
