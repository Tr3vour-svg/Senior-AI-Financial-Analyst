from financial_analyst.config import Settings, require_key


def test_defaults_match_the_deployed_index(monkeypatch):
    for var in ("PINECONE_INDEX", "PINECONE_NAMESPACE", "HYBRID_ALPHA"):
        monkeypatch.delenv(var, raising=False)
    s = Settings()
    assert (s.index_name, s.namespace, s.hybrid_alpha) == ("big-tech-rag-2026", "financial-reports", 0.7)
    assert s.text_preview_chars == 1000


def test_environment_overrides_and_bad_numbers(monkeypatch):
    monkeypatch.setenv("PINECONE_INDEX", "other")
    monkeypatch.setenv("HYBRID_ALPHA", "0.4")
    monkeypatch.setenv("TOP_K_PER_QUERY", "not-a-number")
    s = Settings()
    assert s.index_name == "other" and s.hybrid_alpha == 0.4 and s.top_k_per_query == 10


def test_keys_are_read_lazily_and_required_keys_raise(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    s = Settings()
    assert s.openrouter_api_key is None
    try:
        require_key(s.openrouter_api_key, "OPENROUTER_API_KEY")
    except RuntimeError as exc:
        assert "OPENROUTER_API_KEY" in str(exc)
    else:
        raise AssertionError("expected RuntimeError")
