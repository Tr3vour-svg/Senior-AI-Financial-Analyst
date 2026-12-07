"""Hybrid (dense + sparse) retrieval, multi-query expansion and reranking.

Pinecone's hybrid search is done by scaling the dense vector by ``alpha`` and the
sparse vector by ``1 - alpha`` (the index must use the ``dotproduct`` metric).
This module implements that directly instead of relying on
``langchain_community``'s retriever, which changes between releases.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .config import Settings, get_settings

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Pure helpers (no external services; unit tested)
# --------------------------------------------------------------------------- #
def hybrid_scale(dense: Sequence[float], sparse: Dict[str, list], alpha: float) -> Tuple[List[float], Dict[str, list]]:
    """Convex-combine dense and sparse query vectors (``alpha`` weights dense)."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1")
    scaled_sparse = {
        "indices": list(sparse["indices"]),
        "values": [v * (1 - alpha) for v in sparse["values"]],
    }
    return [v * alpha for v in dense], scaled_sparse


def doc_key(doc: Any) -> Tuple[Any, Any, str]:
    """Identity used for de-duplication: source, page and a content prefix."""
    meta = doc.metadata or {}
    return (meta.get("source"), meta.get("page"), (doc.page_content or "")[:120])


def dedupe_docs(docs: Sequence[Any]) -> List[Any]:
    """Drop repeated chunks, preserving order."""
    seen = set()
    unique = []
    for doc in docs:
        key = doc_key(doc)
        if key not in seen:
            seen.add(key)
            unique.append(doc)
    return unique


def merge_ranked_lists(result_lists: Sequence[Sequence[Any]], k: int = 60) -> List[Any]:
    """Reciprocal-rank-fusion across several result lists.

    Chunks that appear high in many of the expanded queries rise to the top,
    which beats simply concatenating the lists.
    """
    scores: Dict[Tuple, float] = {}
    first_seen: Dict[Tuple, Any] = {}
    for results in result_lists:
        for rank, doc in enumerate(results):
            key = doc_key(doc)
            first_seen.setdefault(key, doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
    ordered = sorted(scores, key=lambda key: scores[key], reverse=True)
    return [first_seen[key] for key in ordered]


def parse_query_variants(text: str, limit: int) -> List[str]:
    """Turn an LLM reply into a clean list of alternative queries."""
    variants = []
    for line in text.splitlines():
        line = line.strip().lstrip("-*•0123456789.) ").strip()
        if line and line not in variants:
            variants.append(line)
    return variants[:limit]


# --------------------------------------------------------------------------- #
# Retriever
# --------------------------------------------------------------------------- #
class HybridRetriever:
    """Dense + BM25 retrieval from Pinecone, with optional multi-query and rerank."""

    def __init__(
        self,
        index: Any,
        embeddings: Any,
        sparse_encoder: Any,
        *,
        namespace: str,
        alpha: float = 0.7,
        top_k: int = 10,
        text_key: str = "text",
        query_llm: Any | None = None,
        multi_query_count: int = 3,
        reranker: Optional[Callable[[str, List[Any]], List[Any]]] = None,
    ) -> None:
        self.index = index
        self.embeddings = embeddings
        self.sparse_encoder = sparse_encoder
        self.namespace = namespace
        self.alpha = alpha
        self.top_k = top_k
        self.text_key = text_key
        self.query_llm = query_llm
        self.multi_query_count = multi_query_count
        self.reranker = reranker

    # -- single query ------------------------------------------------------- #
    def _document(self, match: Any):
        from langchain_core.documents import Document

        if isinstance(match, dict):
            raw_metadata, score = match.get("metadata"), match.get("score")
        else:
            raw_metadata, score = getattr(match, "metadata", None), getattr(match, "score", None)
        metadata = dict(raw_metadata or {})
        text = metadata.pop(self.text_key, "")
        metadata["score"] = score
        return Document(page_content=text, metadata=metadata)

    def search(self, query: str) -> List[Any]:
        """Run one hybrid query and return Documents."""
        dense = self.embeddings.embed_query(query)
        sparse = self.sparse_encoder.encode_queries(query)
        dense, sparse = hybrid_scale(dense, sparse, self.alpha)
        response = self.index.query(
            vector=dense,
            sparse_vector=sparse,
            top_k=self.top_k,
            include_metadata=True,
            namespace=self.namespace,
        )
        matches = getattr(response, "matches", None)
        if matches is None:
            matches = response.get("matches", [])
        return [self._document(m) for m in matches]

    # -- multi-query -------------------------------------------------------- #
    def expand_query(self, query: str) -> List[str]:
        """Original query plus LLM-written variants (best effort)."""
        if not self.query_llm or self.multi_query_count <= 0:
            return [query]
        prompt = (
            f"Write {self.multi_query_count} different search queries that would help "
            "find passages in SEC 10-K filings to answer the question below. "
            "Vary the wording and include company names and financial terms. "
            "Return one query per line and nothing else.\n\n"
            f"Question: {query}"
        )
        try:
            reply = self.query_llm.invoke(prompt).content
            variants = parse_query_variants(reply, self.multi_query_count)
        except Exception as exc:  # expansion is optional; never fail the request
            log.warning("Query expansion failed (%s); using the original query only.", exc)
            variants = []
        return [query] + [v for v in variants if v != query]

    def retrieve(self, query: str) -> List[Any]:
        """Full retrieval: expand, search in parallel, fuse, rerank."""
        queries = self.expand_query(query)
        if len(queries) == 1:
            results = [self.search(queries[0])]
        else:
            with ThreadPoolExecutor(max_workers=len(queries)) as pool:
                results = list(pool.map(self.search, queries))
        docs = merge_ranked_lists(results)
        if self.reranker and docs:
            try:
                docs = self.reranker(query, docs)
            except Exception as exc:
                log.warning("Reranker failed (%s); returning fused results.", exc)
        return docs


# --------------------------------------------------------------------------- #
# Reranking (FlashRank runs locally on CPU)
# --------------------------------------------------------------------------- #
def make_flashrank_reranker(top_n: int = 10) -> Optional[Callable[[str, List[Any]], List[Any]]]:
    """Return a rerank function, or ``None`` if flashrank is not installed."""
    try:
        from flashrank import Ranker, RerankRequest
    except ImportError:
        log.warning("flashrank is not installed; reranking disabled.")
        return None

    ranker = Ranker()

    def rerank(query: str, docs: List[Any]) -> List[Any]:
        passages = [
            {"id": i, "text": d.page_content, "meta": d.metadata} for i, d in enumerate(docs)
        ]
        ranked = ranker.rerank(RerankRequest(query=query, passages=passages))
        ordered = []
        for item in ranked[:top_n]:
            doc = docs[int(item["id"])]
            doc.metadata["rerank_score"] = float(item.get("score", 0.0))
            ordered.append(doc)
        return ordered

    return rerank


def build_retriever(settings: Settings | None = None, *, rerank: bool = True) -> HybridRetriever:
    """Wire up the production retriever from settings."""
    from .bm25 import load_encoder
    from .models import build_embeddings, build_fast_llm, get_pinecone_client

    s = settings or get_settings()
    index = get_pinecone_client().Index(s.index_name)
    return HybridRetriever(
        index=index,
        embeddings=build_embeddings(s),
        sparse_encoder=load_encoder(s),
        namespace=s.namespace,
        alpha=s.hybrid_alpha,
        top_k=s.top_k_per_query,
        query_llm=build_fast_llm(s),
        multi_query_count=s.multi_query_count,
        reranker=make_flashrank_reranker(s.rerank_top_n) if rerank else None,
    )
