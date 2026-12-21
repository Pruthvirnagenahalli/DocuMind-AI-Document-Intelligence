from uuid import uuid4

from backend.app.models import Document, DocumentChunk
from backend.app.services.rag_service import (
    RAG_SYSTEM_PROMPT,
    build_rag_messages,
    hydrate_context_from_db,
)
from backend.app.services.vector_store import VectorSearchHit


def test_hydrate_context_verifies_pg_skips_stale_and_respects_budget(db_session):
    doc = Document(
        filename="manual.pdf",
        file_type=".pdf",
        file_size_bytes=500,
        content_sha256="b" * 64,
        extracted_text="full text",
        page_count=2,
        chunk_count=2,
        status="indexed",
    )
    db_session.add(doc)
    db_session.flush()
    c0 = DocumentChunk(
        document_id=doc.id,
        chunk_index=0,
        page_number=1,
        chunk_text="Alpha " * 30,
        word_count=30,
    )
    c1 = DocumentChunk(
        document_id=doc.id,
        chunk_index=1,
        page_number=2,
        chunk_text="Beta " * 30,
        word_count=30,
    )
    db_session.add_all([c0, c1])
    db_session.commit()

    hits = [
        VectorSearchHit(
            chunk_id=uuid4(),  # Stale vector not in PostgreSQL
            document_id=doc.id,
            chunk_index=99,
            page_number=9,
            filename="ghost.pdf",
            file_type=".pdf",
            chunk_text="ghost",
            score=0.99,
            distance=0.01,
        ),
        VectorSearchHit(
            chunk_id=c0.id,
            document_id=doc.id,
            chunk_index=0,
            page_number=1,
            filename="manual.pdf",
            file_type=".pdf",
            chunk_text="ignored",
            score=0.88,
            distance=0.12,
        ),
        VectorSearchHit(
            chunk_id=c1.id,
            document_id=doc.id,
            chunk_index=1,
            page_number=2,
            filename="manual.pdf",
            file_type=".pdf",
            chunk_text="ignored",
            score=0.77,
            distance=0.23,
        ),
    ]

    # Budget enough for only the first valid source
    ctx = hydrate_context_from_db(db_session, hits, max_context_chars=260, min_score=0.5)
    assert len(ctx.citations) == 1
    assert ctx.citations[0]["source_index"] == 1
    assert ctx.citations[0]["chunk_id"] == str(c0.id)
    assert ctx.citations[0]["filename"] == "manual.pdf"
    assert ctx.citations[0]["page_number"] == 1
    assert "[Source 1 | Document: manual.pdf | Page: 1 | Chunk: 0]" in ctx.context_text
    assert "ghost.pdf" not in ctx.context_text


def test_hydrate_context_filters_below_min_score(db_session):
    hit = VectorSearchHit(
        chunk_id=uuid4(),
        document_id=uuid4(),
        chunk_index=0,
        page_number=1,
        filename="low.txt",
        file_type=".txt",
        chunk_text="irrelevant",
        score=0.1,
        distance=0.9,
    )
    ctx = hydrate_context_from_db(db_session, [hit], max_context_chars=1000, min_score=0.5)
    assert ctx.context_text == ""
    assert ctx.citations == []


def test_build_rag_messages_includes_grounding_rules_and_history():
    msgs = build_rag_messages(
        question="What is the SLA?",
        context_text="[Source 1 | Document: sla.pdf | Page: 1 | Chunk: 0]\n99.9% uptime.",
        history_messages=[
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "system", "content": "Should be skipped"},
        ],
    )
    assert msgs[0] == {"role": "system", "content": RAG_SYSTEM_PROMPT}
    assert "ONLY" in msgs[0]["content"]
    assert "[Source N]" in msgs[0]["content"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert "99.9% uptime." in msgs[-1]["content"]
    assert "Question: What is the SLA?" in msgs[-1]["content"]
