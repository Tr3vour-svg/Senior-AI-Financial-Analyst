# Senior AI Financial Analyst

An agentic RAG platform for multimodal 10-K analysis and cross-company intelligence. It answers questions about FY2025 filings from ten big-tech companies (Alphabet, Amazon, Apple, ASML, Broadcom, Meta, Microsoft, NVIDIA, Tesla, TSMC), with a source file and page cited for every figure.

> The project began as a Colab notebook. It is now a normal Python package with a CLI, an API and a web UI. The original notebook was removed from the repository and remains available in the git history (commit `33c285a` and earlier).

## How it works

```
 PDF filings ──► layout-aware partitioning (unstructured, hi-res)
             ──► title-based chunking, tables preserved
             ──► AI enrichment (DeepSeek summary per chunk)
             ──► Pinecone hybrid index  (dense: text-embedding-3-small + sparse: BM25)      [offline, scripts/ingest.py]

 Question ──► rephrase using chat history (GPT-4o-mini)
          ──► multi-query expansion ─► hybrid search per query ─► reciprocal-rank fusion
          ──► FlashRank rerank
          ──► GPT-4o answer with [Source, Page] citations (streamed)                          [online, the app]
```

The running app only needs the **existing Pinecone index**; the PDFs are not required.

## Project layout

```
src/financial_analyst/
├── config.py          settings from environment variables / .env
├── models.py          LLM and embedding factories (OpenRouter, DeepSeek)
├── bm25.py            load / save / rebuild the BM25 sparse encoder
├── retrieval.py       hybrid search, multi-query expansion, rank fusion, reranking
├── generation.py      prompts, context formatting, streaming
├── memory.py          per-conversation memory
├── pipeline.py        AnalystPipeline: ask() and stream()
├── evaluation.py      RAGAS scoring (faithfulness, answer relevancy)
├── indexing.py        create the hybrid index and upload vectors
└── ingestion/         partition.py, chunking.py, enrichment.py   (offline only)
backend/main.py        FastAPI service
frontend/app.py        Streamlit dashboard
scripts/               ingest.py, build_bm25.py, chat.py, evaluate.py
tests/                 pytest suite (no network or API keys needed)
```

## Quick start

### 1. Install and configure

```bash
git clone https://github.com/Tr3vour-svg/Senior-AI-Financial-Analyst.git
cd Senior-AI-Financial-Analyst
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt && pip install -e .

cp .env.example .env        # then add OPENROUTER_API_KEY and PINECONE_API_KEY
```

### 2. Build the keyword encoder (once)

Keyword (BM25) search needs an encoder fitted on the filings. The PDFs are not in this repository, so rebuild it from the text previews already stored in Pinecone:

```bash
python scripts/build_bm25.py        # writes artifacts/bm25_params.json
```

Without this file the app still works, using a generic pre-fitted encoder, but keyword matching on 10-K vocabulary will be weaker.

### 3. Run it

```bash
python scripts/chat.py                          # command-line chat

uvicorn backend.main:app --reload               # API on http://localhost:8000  (docs at /docs)
pip install -r requirements-frontend.txt
streamlit run frontend/app.py                   # UI on http://localhost:8501
```

Or with Docker (needs `.env` and `artifacts/bm25_params.json`):

```bash
docker compose up --build
```

## API

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Readiness and sample count |
| POST | `/analyze` | Full answer as JSON: `{"query": "...", "thread_id": "..."}` |
| POST | `/analyze/stream` | Newline-delimited JSON events: `status`, `token`, `complete`, `error` |
| GET / DELETE | `/conversation/{thread_id}` | Read or clear a conversation |
| GET | `/evaluation/samples` | Captured question/answer/context samples |
| POST | `/evaluation/reset` | Clear captured samples |

## Evaluating answer quality

```bash
pip install -r requirements-eval.txt
python scripts/evaluate.py                       # built-in questions
python scripts/evaluate.py --questions my_questions.txt --output results.csv
```

Scores faithfulness and answer relevancy with RAGAS (GPT-4o as judge) and lists the low-scoring questions.

## Re-building the index from PDFs

Only needed to add filings or recreate the index.

```bash
pip install -r requirements-ingest.txt          # also needs poppler-utils and tesseract-ocr
# put the PDFs in data/pdfs/ and set DEEPSEEK_API_KEY
python scripts/ingest.py --pdf-dir data/pdfs
```

Each stage is cached under `cache/` (per-PDF partitioning, then the LLM summaries), so an interrupted run resumes without repeating paid calls. This also saves the matching BM25 parameters.

## Configuration

All settings are environment variables; see [`.env.example`](.env.example). Useful ones: `HYBRID_ALPHA` (1.0 = dense only, 0.0 = keyword only; default 0.7), `REASONING_MODEL`, `FAST_MODEL`, `PINECONE_INDEX`, `PINECONE_NAMESPACE`, `CORS_ORIGINS`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite uses fakes for models and Pinecone, so it runs offline.

## Changes from the notebook

- API keys come from environment variables instead of Colab `userdata`.
- The BM25 encoder is saved to disk and loaded at start-up (the notebook re-fitted it on in-memory chunks, and the earlier `backend/` used a placeholder that made keyword search ineffective).
- Retrieval is implemented directly against Pinecone (no dependence on `langchain_community`'s hybrid retriever), with reciprocal-rank fusion across expanded queries.
- Answers use the cited, step-by-step prompt from the notebook and stream token by token.
- Conversation memory is per `thread_id` (it was one global buffer) and bounded in size.
- Caches use JSON/JSONL instead of pickle, written atomically, one partition file per PDF.
- The index creation step no longer deletes an existing index with the wrong metric; it stops with an explanation.
- The "[CONFIRMED FINANCIAL DATA]" banner was removed: it labelled model output as verified.
- The unsupported `reasoning_effort` option on the GPT-4o RAGAS judge was removed.
