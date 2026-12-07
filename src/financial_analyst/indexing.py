"""Create the hybrid Pinecone index and upload dense + sparse vectors."""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Sequence

from .bm25 import fit_encoder, save_encoder
from .config import Settings, get_settings

log = logging.getLogger(__name__)

BATCH_SIZE = 100


def ensure_index(pc: Any, name: str, dimension: int) -> None:
    """Create a serverless ``dotproduct`` index if it does not exist.

    Hybrid search needs the ``dotproduct`` metric. If an index with that name
    already exists with another metric this raises instead of deleting it (the
    notebook deleted it automatically, which is destructive).
    """
    from pinecone import ServerlessSpec

    existing = {idx.name for idx in pc.list_indexes()}
    if name in existing:
        metric = pc.describe_index(name).metric
        if metric != "dotproduct":
            raise RuntimeError(
                f"Index {name!r} uses metric {metric!r}, but hybrid search needs 'dotproduct'. "
                "Delete it in the Pinecone console or choose another PINECONE_INDEX."
            )
        log.info("Index %r already exists and is hybrid-compatible.", name)
        return

    log.info("Creating hybrid-capable serverless index %r...", name)
    pc.create_index(
        name=name,
        dimension=dimension,
        metric="dotproduct",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    while not pc.describe_index(name).status["ready"]:
        time.sleep(1)


def build_vectors(
    texts: Sequence[str],
    metadatas: Sequence[Dict[str, Any]],
    dense: Sequence[Sequence[float]],
    sparse: Sequence[Dict[str, list]],
    *,
    namespace: str,
    start_id: int,
    preview_chars: int,
) -> List[Dict[str, Any]]:
    """Assemble upsert payloads. Ids are ``<namespace>_<n>`` (deterministic, so re-runs overwrite)."""
    vectors = []
    for offset, (text, meta, d, s) in enumerate(zip(texts, metadatas, dense, sparse)):
        vectors.append(
            {
                "id": f"{namespace}_{start_id + offset}",
                "values": list(d),
                "sparse_values": s,
                "metadata": {**meta, "text": text[:preview_chars]},
            }
        )
    return vectors


def index_documents(docs: Sequence[Any], settings: Settings | None = None) -> int:
    """Embed ``docs`` (dense + BM25) and upsert them. Returns the number uploaded.

    Also saves the fitted BM25 parameters so the running app can load the exact
    encoder used here, instead of re-fitting on the raw documents.
    """
    from .models import build_embeddings, get_pinecone_client

    s = settings or get_settings()
    if not docs:
        raise ValueError("No documents to index.")

    pc = get_pinecone_client()
    ensure_index(pc, s.index_name, s.embedding_dimension)
    index = pc.Index(s.index_name)
    embeddings = build_embeddings(s)

    log.info("Fitting BM25 on %d documents...", len(docs))
    encoder = fit_encoder(d.page_content for d in docs)
    save_encoder(encoder, s.bm25_path)

    total = len(docs)
    for start in range(0, total, BATCH_SIZE):
        batch = docs[start : start + BATCH_SIZE]
        texts = [d.page_content for d in batch]
        metadatas = [d.metadata for d in batch]
        vectors = build_vectors(
            texts,
            metadatas,
            embeddings.embed_documents(texts),
            encoder.encode_documents(texts),
            namespace=s.namespace,
            start_id=start,
            preview_chars=s.text_preview_chars,
        )
        index.upsert(vectors=vectors, namespace=s.namespace)
        log.info("Uploaded %d/%d", min(start + BATCH_SIZE, total), total)
    return total
