from collections.abc import Iterator
from dataclasses import dataclass
import logging
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.models import Document, DocumentChunk
from backend.app.services.embedding_service import EmbeddingBackend
from backend.app.services.llm_service import LLMBackend
from backend.app.services.vector_store import ChromaVectorStore, VectorSearchHit

logger = logging.getLogger(__name__)

INSUFFICIENT_CONTEXT_ANSWER = (
    "I could not find relevant information in the indexed documents "
    "to answer this question."
)

RAG_SYSTEM_PROMPT = (
    "You are DocuMind, a document intelligence assistant.\n"
    "Answer the user's question strictly using ONLY the provided numbered document sources.\n"
    "Rules:\n"
    "1. Cite supporting sources inline using [Source N] matching the exact source numbers provided.\n"
    "2. Never invent source numbers, page numbers, filenames, or citations.\n"
    "3. Do NOT use outside knowledge or speculate.\n"
    "4. If the provided sources do not contain enough information to answer the question, "
    "explicitly state that the provided documents do not contain sufficient information.\n"
    "5. Keep the answer concise, accurate, and directly grounded in the sources."
)

SUMMARY_INSTRUCTIONS = {
    "brief": "Write a concise summary (3-5 sentences) capturing the main points.",
    "detailed": "Write a clear, structured, detailed summary covering all major topics and facts.",
    "bullet_points": "Summarize the key points as clear bullet points.",
}

SUMMARY_SYSTEM_PROMPT = (
    "You are DocuMind, a document summarization assistant.\n"
    "Summarize ONLY facts present in the provided document text.\n"
    "Do NOT add outside information, assumptions, or fabricated details."
)


@dataclass(frozen=True)
class RetrievedContext:
    """Hydrated PostgreSQL sources formatted for grounded LLM prompting."""

    context_text: str
    citations: list[dict[str, Any]]


def _make_excerpt(text: str, max_chars: int = 240) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return f"{cleaned[: max_chars - 3].rstrip()}..."


def search_vector_hits(
    query: str,
    embedding_service: EmbeddingBackend,
    vector_store: ChromaVectorStore,
    *,
    top_k: int,
    document_id: UUID | None = None,
    page_number: int | None = None,
) -> list[VectorSearchHit]:
    """Thread-safe semantic retrieval (no SQLAlchemy Session access)."""
    query_embedding = embedding_service.embed_query(query)
    return vector_store.similarity_search(
        query_embedding=query_embedding,
        top_k=top_k,
        document_id=document_id,
        page_number=page_number,
    )


def hydrate_context_from_db(
    db: Session,
    hits: list[VectorSearchHit],
    *,
    max_context_chars: int,
    min_score: float = 0.58,
) -> RetrievedContext:
    """
    Verify vector hits against PostgreSQL (source of truth), filter by minimum
    similarity score, build numbered context text, and construct accurate citations.
    """
    if not hits:
        return RetrievedContext(context_text="", citations=[])

    filtered_hits = [hit for hit in hits if hit.score >= min_score]
    if not filtered_hits:
        return RetrievedContext(context_text="", citations=[])

    chunk_ids = [hit.chunk_id for hit in filtered_hits]
    rows = db.execute(
        select(DocumentChunk, Document)
        .join(Document, DocumentChunk.document_id == Document.id)
        .where(DocumentChunk.id.in_(chunk_ids))
    ).all()
    chunk_map = {chunk.id: (chunk, doc) for chunk, doc in rows}

    context_blocks: list[str] = []
    citations: list[dict[str, Any]] = []
    total_chars = 0
    seen_chunk_ids: set[UUID] = set()

    for hit in filtered_hits:
        if hit.chunk_id in seen_chunk_ids:
            continue
        match = chunk_map.get(hit.chunk_id)
        if match is None:
            logger.warning(
                "Skipping stale vector hit %s missing from PostgreSQL.",
                hit.chunk_id,
            )
            continue

        chunk, doc = match
        source_index = len(citations) + 1
        block = (
            f"[Source {source_index} | Document: {doc.filename} | "
            f"Page: {chunk.page_number} | Chunk: {chunk.chunk_index}]\n"
            f"{chunk.chunk_text}"
        )

        # Respect context budget while always keeping at least the top source.
        separator_len = 2 if context_blocks else 0
        if context_blocks and total_chars + separator_len + len(block) > max_context_chars:
            break

        seen_chunk_ids.add(chunk.id)
        context_blocks.append(block)
        total_chars += separator_len + len(block)
        citations.append(
            {
                "source_index": source_index,
                "chunk_id": str(chunk.id),
                "document_id": str(doc.id),
                "filename": doc.filename,
                "file_type": doc.file_type,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "score": round(hit.score, 6),
                "excerpt": _make_excerpt(chunk.chunk_text),
            }
        )

    return RetrievedContext(
        context_text="\n\n".join(context_blocks),
        citations=citations,
    )


def build_rag_messages(
    question: str,
    context_text: str,
    history_messages: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Construct strict context-grounded chat messages with bounded history."""
    messages: list[dict[str, str]] = [
        {"role": "system", "content": RAG_SYSTEM_PROMPT}
    ]

    for msg in history_messages or []:
        role = msg.get("role")
        content = msg.get("content", "")
        if role in {"user", "assistant"} and content.strip():
            messages.append({"role": role, "content": content})

    user_prompt = (
        f"Document Sources:\n{context_text}\n\n"
        f"Question: {question.strip()}\n\n"
        "Answer using only the document sources above and cite them as [Source N]."
    )
    messages.append({"role": "user", "content": user_prompt})
    return messages


def generate_grounded_answer(
    question: str,
    context_text: str,
    history_messages: list[dict[str, str]],
    llm_service: LLMBackend,
    *,
    num_predict: int | None = None,
) -> str:
    """Thread-safe grounded answer generation via the configured LLM backend."""
    messages = build_rag_messages(
        question=question,
        context_text=context_text,
        history_messages=history_messages,
    )
    return llm_service.chat(messages, num_predict=num_predict)


def stream_grounded_answer(
    question: str,
    context_text: str,
    history_messages: list[dict[str, str]],
    llm_service: LLMBackend,
    *,
    num_predict: int | None = None,
) -> Iterator[str]:
    """Thread-safe streaming grounded answer generation via the LLM backend."""
    messages = build_rag_messages(
        question=question,
        context_text=context_text,
        history_messages=history_messages,
    )
    return llm_service.stream_chat(messages, num_predict=num_predict)


def _build_summary_messages(
    extracted_text: str,
    filename: str,
    summary_type: str,
    max_context_chars: int,
) -> list[dict[str, str]]:
    instruction = SUMMARY_INSTRUCTIONS.get(summary_type, SUMMARY_INSTRUCTIONS["brief"])
    trimmed_text = extracted_text.strip()
    if len(trimmed_text) > max_context_chars:
        trimmed_text = trimmed_text[:max_context_chars].rstrip()

    return [
        {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Document: {filename}\n"
                f"Instruction: {instruction}\n\n"
                f"Document Text:\n{trimmed_text}"
            ),
        },
    ]


def generate_document_summary(
    extracted_text: str,
    filename: str,
    summary_type: str,
    llm_service: LLMBackend,
    *,
    max_context_chars: int = 6000,
    num_predict: int | None = None,
) -> str:
    """Thread-safe grounded document summarization via the configured LLM backend."""
    messages = _build_summary_messages(
        extracted_text=extracted_text,
        filename=filename,
        summary_type=summary_type,
        max_context_chars=max_context_chars,
    )
    return llm_service.chat(messages, num_predict=num_predict)


def stream_document_summary(
    extracted_text: str,
    filename: str,
    summary_type: str,
    llm_service: LLMBackend,
    *,
    max_context_chars: int = 6000,
    num_predict: int | None = None,
) -> Iterator[str]:
    """Thread-safe streaming document summarization via the LLM backend."""
    messages = _build_summary_messages(
        extracted_text=extracted_text,
        filename=filename,
        summary_type=summary_type,
        max_context_chars=max_context_chars,
    )
    return llm_service.stream_chat(messages, num_predict=num_predict)
