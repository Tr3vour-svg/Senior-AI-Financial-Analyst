#!/usr/bin/env python
"""Rebuild the BM25 keyword encoder from the text already stored in Pinecone.

The original PDFs are not in this repository, so the encoder can't be re-fitted on
them. The index stores a text preview with every vector; this script downloads
those previews, fits the encoder on them and saves artifacts/bm25_params.json
(the file the app loads at start-up). Run it once after cloning.

    python scripts/build_bm25.py
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from financial_analyst.bm25 import export_corpus_from_index, fit_encoder, save_encoder
from financial_analyst.config import get_settings
from financial_analyst.models import get_pinecone_client


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    index = get_pinecone_client().Index(settings.index_name)
    stats = index.describe_index_stats()
    count = (stats.get("namespaces", {}).get(settings.namespace) or {}).get("vector_count", 0)
    print(f"Index {settings.index_name!r}, namespace {settings.namespace!r}: {count} vectors")
    if not count:
        print("Namespace is empty or missing; check PINECONE_INDEX / PINECONE_NAMESPACE.")
        return 1

    texts = export_corpus_from_index(index, settings.namespace)
    if not texts:
        print("No text previews found in the vector metadata (expected a 'text' field).")
        return 1
    encoder = fit_encoder(texts)
    path = save_encoder(encoder, settings.bm25_path)
    print(f"Fitted BM25 on {len(texts)} previews and saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
