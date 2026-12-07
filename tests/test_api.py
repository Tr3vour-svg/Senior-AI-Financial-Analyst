"""API tests. Skipped automatically when FastAPI / httpx are not installed."""
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from conftest import FakeLLM, FakeRetriever  # noqa: E402
from financial_analyst.pipeline import AnalystPipeline  # noqa: E402


@pytest.fixture
def client(docs, monkeypatch):
    from backend import main

    pipeline = AnalystPipeline(FakeRetriever(docs), FakeLLM(tokens=["Hi ", "there"]), FakeLLM(), context_docs=2)
    monkeypatch.setattr(main, "_pipeline", pipeline)
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "healthy" and body["retriever_ready"] is True


def test_analyze(client):
    r = client.post("/analyze", json={"query": "q", "thread_id": "t"})
    assert r.status_code == 200
    data = r.json()
    assert data["answer"] == "fake answer" and data["metadata"]["num_docs"] == 2


def test_analyze_validates_input(client):
    assert client.post("/analyze", json={"query": ""}).status_code == 422


def test_stream_is_ndjson_ending_with_complete(client):
    r = client.post("/analyze/stream", json={"query": "q", "thread_id": "t"})
    events = [json.loads(line) for line in r.text.splitlines() if line]
    assert "".join(e["content"] for e in events if e["type"] == "token") == "Hi there"
    assert events[-1]["type"] == "complete"


def test_conversation_and_evaluation_endpoints(client):
    client.post("/analyze", json={"query": "q", "thread_id": "t"})
    assert client.get("/conversation/t").json()["length"] == 2
    assert client.get("/evaluation/samples").json()["count"] == 1
    assert client.post("/evaluation/reset").json()["removed"] == 1
    assert client.delete("/conversation/t").json()["status"] == "cleared"
    assert client.delete("/conversation/t").json()["status"] == "not_found"
