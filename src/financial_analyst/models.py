"""Factories for LLMs and embeddings (OpenRouter / DeepSeek)."""
from __future__ import annotations

from functools import lru_cache

from .config import (
    DEEPSEEK_BASE_URL,
    OPENROUTER_BASE_URL,
    Settings,
    get_settings,
    require_key,
)


def _chat(model: str, api_key: str, base_url: str, temperature: float, **kwargs):
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        **kwargs,
    )


def build_reasoning_llm(settings: Settings | None = None):
    """Primary answer model. Temperature 0 for factual precision."""
    s = settings or get_settings()
    return _chat(
        s.reasoning_model,
        require_key(s.openrouter_api_key, "OPENROUTER_API_KEY"),
        OPENROUTER_BASE_URL,
        temperature=0,
        timeout=120,
    )


def build_fast_llm(settings: Settings | None = None):
    """Cheap model for query expansion and question rephrasing."""
    s = settings or get_settings()
    return _chat(
        s.fast_model,
        require_key(s.openrouter_api_key, "OPENROUTER_API_KEY"),
        OPENROUTER_BASE_URL,
        temperature=0.2,
        timeout=60,
    )


def build_enrichment_llm(settings: Settings | None = None):
    """DeepSeek model used to summarise chunks during ingestion."""
    s = settings or get_settings()
    return _chat(
        s.enrichment_model,
        require_key(s.deepseek_api_key, "DEEPSEEK_API_KEY"),
        DEEPSEEK_BASE_URL,
        temperature=0,
        max_tokens=1024,
        timeout=60,
    )


def build_embeddings(settings: Settings | None = None):
    """OpenAI embeddings routed through OpenRouter."""
    from langchain_openai import OpenAIEmbeddings

    s = settings or get_settings()
    return OpenAIEmbeddings(
        model=s.embedding_model,
        api_key=require_key(s.openrouter_api_key, "OPENROUTER_API_KEY"),
        base_url=OPENROUTER_BASE_URL,
        # OpenRouter expects plain strings, not pre-tokenised ids.
        check_embedding_ctx_length=False,
    )


@lru_cache(maxsize=1)
def get_pinecone_client():
    """Shared Pinecone client."""
    from pinecone import Pinecone

    return Pinecone(api_key=require_key(get_settings().pinecone_api_key, "PINECONE_API_KEY"))
