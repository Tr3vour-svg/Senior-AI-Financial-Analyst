"""Shared fakes: tests never touch the network or require the heavy dependencies."""
from types import SimpleNamespace

import pytest


def make_doc(text="text", source="NVIDIA_2025.pdf", page=10, **extra):
    meta = {"source": source, "page": page, **extra}
    return SimpleNamespace(page_content=text, metadata=meta)


class FakeLLM:
    """Stands in for a chat model: ``invoke`` and ``stream``."""

    def __init__(self, reply="fake answer", tokens=None, fail=False):
        self.reply = reply
        self.tokens = tokens or ["fake ", "answer"]
        self.fail = fail
        self.calls = []

    def invoke(self, prompt):
        self.calls.append(prompt)
        if self.fail:
            raise RuntimeError("llm down")
        return SimpleNamespace(content=self.reply)

    def stream(self, prompt):
        self.calls.append(prompt)
        for t in self.tokens:
            yield SimpleNamespace(content=t)


class FakeRetriever:
    def __init__(self, docs):
        self.docs = docs
        self.queries = []

    def retrieve(self, query):
        self.queries.append(query)
        return list(self.docs)


@pytest.fixture
def docs():
    return [
        make_doc("NVIDIA revenue was $130.5 billion.", "NVIDIA_2025.pdf", 40, has_table=True),
        make_doc("TSMC supplies advanced chips.", "TSMC_2025.pdf", 12),
        make_doc("ASML sells EUV lithography machines.", "ASML_2025.pdf", 7),
    ]
