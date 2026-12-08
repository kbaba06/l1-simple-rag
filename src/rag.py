"""Simple RAG: PDF -> page chunks -> Jina embeddings -> Qdrant -> top-k -> Groq answer."""

import hashlib
import sys
import uuid
from pathlib import Path

import httpx
from liteparse import LiteParse
from qdrant_client import QdrantClient, models

from src.config import settings

SYSTEM_PROMPT = """Answer the question using ONLY the provided context.
Cite sources as [n] matching the numbered context blocks.
If the context does not contain the answer, say so."""


class AlreadyIngestedError(Exception):
    pass


IS_10K_PROMPT = """You classify SEC filings. Given the first pages of a document, decide whether
it is a Form 10-K annual report (amendments, 10-K/A, count; 10-Q, 20-F, 8-K, proxy statements,
glossy annual reports to shareholders and documents that merely discuss a 10-K do not).
Reply with exactly one word: YES or NO."""


def _chat(system: str, user: str, temperature: float = 0.1) -> str:
    r = httpx.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {settings.groq_api_key}"},
        json={
            "model": settings.groq_model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def is_10k(text: str) -> bool:
    """Ask the LLM whether the opening pages belong to a Form 10-K."""
    # ponytail: first ~8k chars only (the cover page decides it); send more if covers get missed
    return _chat(IS_10K_PROMPT, text[:8000], temperature=0).strip().upper().startswith("YES")


def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    """Split text into windows of `size` words, each overlapping the previous by `overlap`."""
    words = text.split()
    step = max(size - overlap, 1)
    return [" ".join(words[i : i + size]) for i in range(0, max(len(words) - overlap, 1), step)]


def _qdrant() -> QdrantClient:
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)


def _embed(texts: list[str], task: str) -> list[list[float]]:
    vectors = []
    for i in range(0, len(texts), 32):
        r = httpx.post(
            settings.jina_embedding_url,
            headers={"Authorization": f"Bearer {settings.jina_api_key}"},
            json={"model": settings.jina_embedding_model, "input": texts[i : i + 32], "task": task},
            timeout=60,
        )
        r.raise_for_status()
        vectors += [d["embedding"] for d in r.json()["data"]]
    return vectors


def _ensure_collection(client: QdrantClient) -> None:
    name = settings.qdrant_collection_name
    if client.collection_exists(name):
        return
    client.create_collection(
        name, vectors_config=models.VectorParams(size=1024, distance=models.Distance.COSINE)
    )
    client.create_payload_index(name, "doc_id", models.PayloadSchemaType.KEYWORD)


def ingest(path: str | Path) -> dict:
    """Parse, chunk, embed and store a 10-K PDF. Rejects non-10-Ks and already-ingested files."""
    path = Path(path)
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Only PDF files are supported, got {path.suffix!r}")
    doc_id = hashlib.sha256(path.read_bytes()).hexdigest()

    client = _qdrant()
    _ensure_collection(client)
    already = client.count(
        settings.qdrant_collection_name,
        count_filter=models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
        ),
    ).count
    if already:
        raise AlreadyIngestedError(f"{path.name} is already ingested")

    pages = LiteParse(output_format="markdown", ocr_enabled=True, image_mode="off").parse(
        str(path)
    ).pages
    if not is_10k(" ".join(p.text or p.markdown or "" for p in pages[:3])):
        raise ValueError(f"{path.name} does not look like a Form 10-K annual report")
    chunks = [
        {"doc_id": doc_id, "source": path.name, "page": p.page_num, "text": c}
        for p in pages
        for c in chunk_words(
            p.markdown or p.text or "", settings.chunk_size, settings.chunk_overlap
        )
        if c.strip()
    ]
    if not chunks:
        raise ValueError(f"No text extracted from {path.name}")

    vectors = _embed([c["text"] for c in chunks], task="retrieval.passage")
    client.upsert(
        settings.qdrant_collection_name,
        points=[
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{i}")), vector=v, payload=c
            )
            for i, (c, v) in enumerate(zip(chunks, vectors))
        ],
    )
    return {"file": path.name, "pages": len(pages), "chunks": len(chunks)}


def ask(question: str) -> str:
    """Retrieve top-k chunks and answer from them, with a numbered source list."""
    if not question.strip():
        raise ValueError("Question cannot be empty")
    hits = _qdrant().query_points(
        settings.qdrant_collection_name,
        query=_embed([question], task="retrieval.query")[0],
        limit=settings.top_k,
    ).points
    if not hits:
        return "No documents ingested yet."

    context = "\n\n".join(
        f"[{i}] ({h.payload['source']}, p.{h.payload['page']})\n{h.payload['text']}"
        for i, h in enumerate(hits, 1)
    )
    answer = _chat(SYSTEM_PROMPT, f"Context:\n{context}\n\nQuestion: {question}")
    sources = "\n".join(
        f"[{i}] {h.payload['source']}, p.{h.payload['page']}" for i, h in enumerate(hits, 1)
    )
    return f"{answer}\n\nSources:\n{sources}"


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("ingest", "ask"):
        sys.exit('Usage: python -m src.rag ingest <file.pdf> | ask "<question>"')
    if sys.argv[1] == "ingest":
        print(ingest(sys.argv[2]))
    else:
        print(ask(" ".join(sys.argv[2:])))
