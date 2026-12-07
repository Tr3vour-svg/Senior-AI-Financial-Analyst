import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "frontend"))
client = pytest.importorskip("client")


def test_parse_ndjson_skips_blank_lines_and_handles_garbage():
    lines = [json.dumps({"type": "token", "content": "a"}), "", None, "   ", "not json", json.dumps([1, 2])]
    events = list(client.parse_ndjson(lines))
    assert events[0] == {"type": "token", "content": "a"}
    assert events[1]["type"] == "error"
    assert len(events) == 2  # the JSON list is ignored


class FakeResponse:
    def __init__(self, lines=(), status=200, payload=None):
        self._lines, self.status, self._payload = lines, status, payload

    ok = property(lambda self: self.status < 400)

    def raise_for_status(self):
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")

    def iter_lines(self, decode_unicode=True):
        return iter(self._lines)

    def json(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeSession:
    def __init__(self, response):
        self.response, self.calls = response, []

    def post(self, url, **kw):
        self.calls.append(("post", url, kw))
        return self.response

    def get(self, url, **kw):
        self.calls.append(("get", url, kw))
        return self.response

    def delete(self, url, **kw):
        self.calls.append(("delete", url, kw))
        return self.response


def test_stream_analysis_posts_to_stream_endpoint_and_yields_events():
    lines = [json.dumps({"type": "status", "content": "x"}), json.dumps({"type": "complete", "metadata": {}})]
    session = FakeSession(FakeResponse(lines))
    events = list(client.stream_analysis("http://api", "q?", "t1", session=session))
    assert [e["type"] for e in events] == ["status", "complete"]
    method, url, kw = session.calls[0]
    assert url == "http://api/analyze/stream" and kw["json"] == {"query": "q?", "thread_id": "t1"} and kw["stream"] is True


def test_stream_analysis_raises_on_http_error():
    with pytest.raises(RuntimeError):
        list(client.stream_analysis("http://api", "q", "t", session=FakeSession(FakeResponse(status=503))))


def test_check_health_reports_unreachable_backend():
    class Down:
        def get(self, *a, **k):
            raise ConnectionError("refused")

    out = client.check_health("http://api", session=Down())
    assert out["retriever_ready"] is False and "refused" in out["error"]
    ok = client.check_health("http://api", session=FakeSession(FakeResponse(payload={"retriever_ready": True})))
    assert ok["retriever_ready"] is True


def test_clear_conversation_never_raises():
    assert client.clear_conversation("http://api", "t", session=FakeSession(FakeResponse())) is True

    class Down:
        def delete(self, *a, **k):
            raise ConnectionError

    assert client.clear_conversation("http://api", "t", session=Down()) is False
