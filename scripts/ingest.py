#!/usr/bin/env python
"""Build (or rebuild) the index from 10-K PDFs.

Not needed to *run* the app: the existing Pinecone index is already populated.
Use this only to add filings or recreate the index.

    python scripts/ingest.py --pdf-dir data/pdfs
    python scripts/ingest.py --pdf-dir data/pdfs --skip-upload   # stop after enrichment
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from financial_analyst.config import get_settings, require_key


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf-dir", type=Path, help="Folder with the PDFs (default: PDF_DIR or data/pdfs)")
    parser.add_argument("--force-partition", action="store_true", help="Ignore cached partitioning results")
    parser.add_argument("--force-enrich", action="store_true", help="Redo the LLM summaries")
    parser.add_argument("--skip-upload", action="store_true", help="Do everything except upload to Pinecone")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    pdf_dir = args.pdf_dir or settings.pdf_dir

    from financial_analyst.ingestion.chunking import create_chunks
    from financial_analyst.ingestion.enrichment import enrich_chunks
    from financial_analyst.ingestion.partition import find_pdfs, partition_all
    from financial_analyst.models import build_enrichment_llm

    pdfs = find_pdfs(pdf_dir)
    if not pdfs:
        print(f"No PDFs found in {pdf_dir}. Put the 10-K files there first.")
        return 1
    require_key(settings.deepseek_api_key, "DEEPSEEK_API_KEY")

    elements = partition_all(pdfs, settings.cache_dir, force=args.force_partition)
    if not elements:
        print("Partitioning produced no elements.")
        return 1
    chunks = create_chunks(elements)
    docs = enrich_chunks(
        chunks,
        build_enrichment_llm(settings),
        settings.cache_dir / "processed_chunks.jsonl",
        force=args.force_enrich,
    )
    print(f"{len(docs)} enriched documents ready.")
    if args.skip_upload:
        return 0

    from financial_analyst.indexing import index_documents

    count = index_documents(docs, settings)
    print(f"Uploaded {count} vectors to index {settings.index_name!r}, namespace {settings.namespace!r}.")
    print(f"BM25 parameters saved to {settings.bm25_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
