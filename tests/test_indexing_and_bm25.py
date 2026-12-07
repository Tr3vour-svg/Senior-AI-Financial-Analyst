from types import SimpleNamespace

import pytest

from financial_analyst.bm25 import export_corpus_from_index
from financial_analyst.indexing import build_vectors, ensure_index


def test_build_vectors_ids_and_text_preview():
    vectors = build_vectors(
        ["a" * 50, "b"],
        [{"source": "S"}, {"source": "T"}],
        [[0.1], [0.2]],
        [{"indices": [1], "values": [1.0]}, {"indices": [2], "values": [2.0]}],
        namespace="ns",
        start_id=100,
        preview_chars=10,
    )
    assert [v["id"] for v in vectors] == ["ns_100", "ns_101"]
    assert vectors[0]["metadata"] == {"source": "S", "text": "a" * 10}
    assert vectors[1]["sparse_values"] == {"indices": [2], "values": [2.0]}


class FakePC:
    def __init__(self, metric=None):
        self.metric = metric
        self.created = []

    def list_indexes(self):
        return [SimpleNamespace(name="idx")] if self.metric else []

    def describe_index(self, name):
        return SimpleNamespace(metric=self.metric, status={"ready": True})

    def create_index(self, **kw):
        self.created.append(kw)
        self.metric = kw["metric"]


@pytest.fixture(autouse=True)
def fake_pinecone(monkeypatch):
    """ensure_index only needs ServerlessSpec from the pinecone package."""
    import sys
    import types

    module = types.ModuleType("pinecone")
    module.ServerlessSpec = lambda **kw: kw
    monkeypatch.setitem(sys.modules, "pinecone", module)


def test_ensure_index_refuses_to_use_or_delete_cosine_index():
    with pytest.raises(RuntimeError, match="dotproduct"):
        ensure_index(FakePC("cosine"), "idx", 1536)


def test_ensure_index_noop_when_hybrid_index_exists():
    pc = FakePC("dotproduct")
    ensure_index(pc, "idx", 1536)
    assert pc.created == []


def test_ensure_index_creates_dotproduct_index_when_missing():
    pc = FakePC(None)
    ensure_index(pc, "idx", 1536)
    assert pc.created[0]["metric"] == "dotproduct" and pc.created[0]["dimension"] == 1536


class FakeIndex:
    def __init__(self, store):
        self.store = store

    def list(self, namespace):
        ids = list(self.store)
        yield ids[:2]
        yield ids[2:]

    def fetch(self, ids, namespace):
        return SimpleNamespace(
            vectors={i: SimpleNamespace(metadata=self.store[i]) for i in ids}
        )


def test_export_corpus_reads_text_previews_across_batches():
    store = {
        "ns_0": {"text": "alpha", "source": "A"},
        "ns_1": {"text": "beta"},
        "ns_2": {"source": "no text"},
        "ns_3": {"text": "gamma"},
    }
    assert export_corpus_from_index(FakeIndex(store), "ns", fetch_size=1) == ["alpha", "beta", "gamma"]
