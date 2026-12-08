# Simple RAG

Upload PDFs, ask questions about them, get answers with file and page citations.

## How it works

1. **Parse**: LiteParse extracts text from each PDF page (OCR enabled for scanned pages).
2. **Chunk**: each page is split into ~300-word chunks with 50-word overlap.
3. **Embed & store**: chunks are embedded with Jina (`jina-embeddings-v3`) and stored in Qdrant with their source file and page number.
4. **Retrieve & answer**: a question is embedded, the top 6 closest chunks are fetched, and Groq (`openai/gpt-oss-120b`) answers using only those chunks, citing them as `[n]`.

Re-uploading the exact same file is rejected (detected by SHA-256 of the file bytes).

## Project structure

```
src/
  config.py   # settings loaded from .env
  rag.py      # ingest + ask pipeline, and CLI
  app.py      # Gradio web UI
```

## Setup

Requires Python 3.11+ and Node.js >= 18 (used by LiteParse).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env   # then fill in your keys
```

### Environment variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `GROQ_API_KEY` | yes | | Groq API key |
| `JINA_API_KEY` | yes | | Jina AI API key |
| `QDRANT_URL` | yes | | Qdrant Cloud cluster URL |
| `QDRANT_API_KEY` | yes | | Qdrant Cloud API key |
| `QDRANT_COLLECTION_NAME` | no | `documents` | Collection to store chunks in |
| `CHUNK_SIZE` | no | `300` | Words per chunk |
| `CHUNK_OVERLAP` | no | `50` | Overlapping words between chunks |
| `TOP_K` | no | `6` | Chunks retrieved per question |

## Run

Web UI (http://localhost:7860): upload a PDF, click **Ingest**, then ask questions in the chat.

```bash
python -m src.app
```

Command line:

```bash
python -m src.rag ingest path/to/file.pdf
python -m src.rag ask "What are the termination clauses?"
```

## Limitations

- Each question is answered independently (no chat memory).
- Dense vector search only: no keyword search or reranking.
- PDF only, and only Form 10-K annual reports: the LLM checks the first 3 pages before ingesting (one extra Groq call per upload).
