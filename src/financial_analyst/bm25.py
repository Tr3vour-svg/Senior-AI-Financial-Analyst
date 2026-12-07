"""BM25 sparse encoder handling.

In the notebook the encoder was re-fitted on the in-memory chunks every session.
The deployed app has no access to the original PDFs, so the fitted parameters
are persisted to a JSON file instead. Two ways to get that file:

* ``scripts/ingest.py`` writes it automatically when documents are indexed.
* ``scripts/build_bm25.py`` rebuilds it from the text stored in the existing
  Pinecone index (see :func:`export_corpus_from_index`).

Sparse *indices* are hashes of the tokens, so they are identical no matter what
corpus the encoder was fitted on. Only the IDF weights depend on the corpus, so a
corpus rebuilt from Pinecone gives query vectors compatible with the stored ones.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Iterator, List

from .config import Settings, get_settings

log = logging.getLogger(__name__)


def fit_encoder(texts: Iterable[str]):
    """Fit a fresh BM25 encoder on ``texts``."""
    from pinecone_text.sparse import BM25Encoder

    texts = [t for t in texts if t]
    if not texts:
        raise ValueError("Cannot fit BM25 on an empty corpus.")
    encoder = BM25Encoder()
    encoder.fit(texts)
    return encoder


def save_encoder(encoder, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoder.dump(str(path))
    log.info("BM25 parameters saved to %s", path)
    return path


def load_encoder(settings: Settings | None = None):
    """Load the saved encoder, or fall back to the generic pre-fitted default.

    The fallback (``BM25Encoder.default()``, fitted on MS MARCO) still gives
    useful keyword matching but its IDF weights are not tuned to 10-K text.
    Run ``python scripts/build_bm25.py`` to create the tuned file.
    """
    from pinecone_text.sparse import BM25Encoder

    s = settings or get_settings()
    if s.bm25_path.exists():
        log.info("Loading BM25 parameters from %s", s.bm25_path)
        encoder = BM25Encoder()
        loaded = encoder.load(str(s.bm25_path))  # returns the encoder in recent versions
        return loaded if loaded is not None else encoder
    log.warning(
        "No BM25 parameters at %s; using the generic default encoder. "
        "Run scripts/build_bm25.py for better keyword matching.",
        s.bm25_path,
    )
    return BM25Encoder.default()


def _iter_id_batches(index, namespace: str) -> Iterator[List[str]]:
    """Yield lists of vector ids (serverless indexes support ``list``)."""
    for batch in index.list(namespace=namespace):
        ids = list(batch)
        if ids:
            yield ids


def export_corpus_from_index(index, namespace: str, text_key: str = "text", fetch_size: int = 100) -> List[str]:
    """Download the stored text previews from a Pinecone index.

    The previews are the first ``TEXT_PREVIEW_CHARS`` characters of each chunk,
    which is enough to estimate document frequencies for BM25.
    """
    texts: List[str] = []
    for ids in _iter_id_batches(index, namespace):
        for start in range(0, len(ids), fetch_size):
            chunk_ids = ids[start : start + fetch_size]
            response = index.fetch(ids=chunk_ids, namespace=namespace)
            vectors = getattr(response, "vectors", None) or response.get("vectors", {})
            for vec in vectors.values():
                metadata = getattr(vec, "metadata", None)
                if metadata is None and isinstance(vec, dict):
                    metadata = vec.get("metadata")
                text = (metadata or {}).get(text_key)
                if text:
                    texts.append(text)
    log.info("Exported %d text previews from namespace %r", len(texts), namespace)
    return texts
