from io import BytesIO
from uuid import UUID, uuid4

from reportlab.pdfgen import canvas
from sqlalchemy import select

from backend.app.main import app
from backend.app.models import ChatMessage, ChatSession, Summary
from backend.app.services.llm_service import (
    LLMHealthStatus,
    LLMModelNotFoundError,
    LLMTimeoutError,
    LLMUnavailableError,
    get_llm_service,
)
from backend.app.services.rag_service import INSUFFICIENT_CONTEXT_ANSWER


def _build_pdf_bytes(pages: list[str]) -> bytes:
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer)
    for text in pages:
        pdf.drawString(72, 720, text)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def test_chat_ask_persists_session_citations_and_history(
    client, db_session, fake_llm_service
):
    pdf_bytes = _build_pdf_bytes(
        [
            "DocuMind uses PostgreSQL 19 for durable relational persistence.",
            "ChromaDB stores 384 dimensional vector embeddings with page metadata.",
        ]
    )
    upload = client.post(
        "/api/documents/upload",
        files={"file": ("arch.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload.status_code == 200
    doc_id = upload.json()["id"]

    # Turn 1 creates a new session
    ask1 = client.post(
        "/api/chat/ask",
        json={"question": "How are vector embeddings stored?", "top_k": 2},
    )
    assert ask1.status_code == 200
    data1 = ask1.json()
    session_id = data1["session_id"]
    assert data1["used_llm"] is True
    assert data1["insufficient_context"] is False
    assert data1["model_name"] == "llama3.2:3b"
    assert len(data1["citations"]) == 2
    assert data1["citations"][0]["document_id"] == doc_id
    assert data1["citations"][0]["filename"] == "arch.pdf"
    assert data1["citations"][0]["page_number"] == 2
    assert len(fake_llm_service.calls) == 1

    # Verify PostgreSQL persistence of user + assistant messages & citations
    msgs = db_session.scalars(
        select(ChatMessage)
        .where(ChatMessage.session_id == UUID(session_id))
        .order_by(ChatMessage.created_at.asc())
    ).all()
    assert [m.role for m in msgs] == ["user", "assistant"]
    assert msgs[1].citations[0]["page_number"] == 2
    assert msgs[1].citations[0]["chunk_id"] == data1["citations"][0]["chunk_id"]

    # Turn 2 reuses session and forwards conversation history
    fake_llm_service.next_response = "Follow-up grounded in [Source 1]."
    ask2 = client.post(
        "/api/chat/ask",
        json={
            "session_id": session_id,
            "question": "And what stores relational data?",
            "top_k": 1,
        },
    )
    assert ask2.status_code == 200
    assert ask2.json()["session_id"] == session_id
    sent_messages = fake_llm_service.calls[1]
    assert [m["role"] for m in sent_messages] == ["system", "user", "assistant", "user"]
    assert sent_messages[1]["content"] == "How are vector embeddings stored?"


def test_document_ask_endpoint_scopes_to_document(client, fake_llm_service):
    doc_a = client.post(
        "/api/documents/upload",
        files={"file": ("alpha.txt", b"Alpha project budget is 50000 dollars", "text/plain")},
    ).json()["id"]
    client.post(
        "/api/documents/upload",
        files={"file": ("beta.txt", b"Beta project budget is 99999 dollars", "text/plain")},
    )

    resp = client.post(
        f"/api/documents/{doc_a}/ask",
        json={"question": "What is the project budget?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["citations"]) == 1
    assert data["citations"][0]["document_id"] == doc_a
    assert data["citations"][0]["filename"] == "alpha.txt"

    missing = client.post(
        f"/api/documents/{uuid4()}/ask",
        json={"question": "Anything?"},
    )
    assert missing.status_code == 404


def test_empty_retrieval_skips_llm_and_returns_grounded_message(
    client, db_session, fake_llm_service
):
    resp = client.post(
        "/api/chat/ask",
        json={"question": "What is the revenue?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["used_llm"] is False
    assert data["insufficient_context"] is True
    assert data["model_name"] is None
    assert data["citations"] == []
    assert data["answer"] == INSUFFICIENT_CONTEXT_ANSWER
    assert len(fake_llm_service.calls) == 0


def test_llm_failure_does_not_persist_fabricated_assistant_message(client, db_session):
    client.post(
        "/api/documents/upload",
        files={"file": ("doc.txt", b"Contract expires on December 31.", "text/plain")},
    )

    class _DownLLM:
        model_name = "llama3.2:3b"

        def chat(self, _messages, **_kwargs):
            raise LLMUnavailableError("Ollama is not running")

        def check_health(self):
            return LLMHealthStatus(False, "unreachable", self.model_name, False, [], "down")

    class _TimeoutLLM:
        model_name = "llama3.2:3b"

        def chat(self, _messages, **_kwargs):
            raise LLMTimeoutError("Timed out")

        def check_health(self):
            return LLMHealthStatus(False, "timeout", self.model_name, False, [], "slow")

    class _MissingModelLLM:
        model_name = "llama3.2:3b"

        def chat(self, _messages, **_kwargs):
            raise LLMModelNotFoundError("Model missing")

        def check_health(self):
            return LLMHealthStatus(False, "model_missing", self.model_name, False, [], "missing")

    app.dependency_overrides[get_llm_service] = lambda: _DownLLM()
    assert client.post("/api/chat/ask", json={"question": "When does it expire?"}).status_code == 503
    assert db_session.scalars(select(ChatSession)).all() == []
    assert db_session.scalars(select(ChatMessage)).all() == []

    app.dependency_overrides[get_llm_service] = lambda: _TimeoutLLM()
    assert client.post("/api/chat/ask", json={"question": "When does it expire?"}).status_code == 504
    assert db_session.scalars(select(ChatMessage)).all() == []

    app.dependency_overrides[get_llm_service] = lambda: _MissingModelLLM()
    assert client.post("/api/chat/ask", json={"question": "When does it expire?"}).status_code == 503
    assert db_session.scalars(select(ChatMessage)).all() == []


def test_summarize_endpoint_and_llm_health(client, db_session, fake_llm_service):
    fake_llm_service.next_response = "- Point one\n- Point two"
    doc_id = client.post(
        "/api/documents/upload",
        files={"file": ("notes.txt", b"Point one details. Point two details.", "text/plain")},
    ).json()["id"]

    sum_resp = client.post(
        f"/api/documents/{doc_id}/summarize",
        json={"summary_type": "bullet_points"},
    )
    assert sum_resp.status_code == 201
    sdata = sum_resp.json()
    assert sdata["summary_type"] == "bullet_points"
    assert sdata["model_name"] == "llama3.2:3b"
    assert sdata["content"] == "- Point one\n- Point two"
    assert len(db_session.scalars(select(Summary)).all()) == 1

    assert client.post(f"/api/documents/{uuid4()}/summarize").status_code == 404

    ok_health = client.get("/health/llm")
    assert ok_health.status_code == 200
    assert ok_health.json()["ollama"] == "connected"
    assert ok_health.json()["model"] == "llama3.2:3b"

    class _DownLLM:
        model_name = "llama3.2:3b"

        def chat(self, _messages, **_kwargs):
            raise LLMUnavailableError("down")

        def check_health(self):
            return LLMHealthStatus(False, "unreachable", self.model_name, False, [], "down")

    app.dependency_overrides[get_llm_service] = lambda: _DownLLM()
    assert client.post(f"/api/documents/{doc_id}/summarize").status_code == 503
    assert len(db_session.scalars(select(Summary)).all()) == 1
    bad_health = client.get("/health/llm")
    assert bad_health.status_code == 503
    assert bad_health.json()["ollama"] == "unreachable"


def test_default_relevance_threshold_value(monkeypatch):
    """Verify the calibrated production default threshold is 0.58."""
    from backend.app.core.config import get_settings

    monkeypatch.delenv("RAG_MIN_SCORE", raising=False)
    get_settings.cache_clear()
    try:
        assert get_settings().rag_min_score == 0.58
    finally:
        get_settings.cache_clear()


def test_calibrated_threshold_positive_negative_and_borderline_queries(
    client, db_session, fake_llm_service, monkeypatch
):
    """
    Regression tests for insufficient-context detection using real measured
    BAAI/bge-small-en-v1.5 cosine scores on the Greenfield Community Library PDF
    under the production default threshold (0.58).
    """
    from backend.app.core.config import get_settings
    from backend.app.models import Document, DocumentChunk
    from backend.app.services.vector_store import VectorSearchHit, get_vector_store

    monkeypatch.setenv("RAG_MIN_SCORE", "0.58")
    get_settings.cache_clear()

    doc = Document(
        filename="documind_sample_test_document.pdf",
        file_type=".pdf",
        file_size_bytes=2048,
        content_sha256="c" * 64,
        extracted_text="Greenfield Community Library sample",
        page_count=3,
        chunk_count=3,
        status="indexed",
    )
    db_session.add(doc)
    db_session.flush()
    c1 = DocumentChunk(
        document_id=doc.id,
        chunk_index=0,
        page_number=1,
        chunk_text="Project name: Greenfield Community Library Location: 18 Lake Road, Greenfield.",
        word_count=12,
    )
    c2 = DocumentChunk(
        document_id=doc.id,
        chunk_index=1,
        page_number=2,
        chunk_text="Student membership costs Rs. 250 per year.",
        word_count=7,
    )
    c3 = DocumentChunk(
        document_id=doc.id,
        chunk_index=2,
        page_number=3,
        chunk_text="A beginner computer skills workshop takes place every Wednesday from 3:00 PM to 4:00 PM.",
        word_count=15,
    )
    db_session.add_all([c1, c2, c3])
    db_session.commit()

    # Exact cosine similarity scores measured against real BAAI/bge-small-en-v1.5
    score_table = {
        "How much does student membership cost?": [(c2, 0.7883), (c3, 0.5616), (c1, 0.4227)],
        "When does the computer workshop take place?": [(c3, 0.6567), (c1, 0.5078), (c2, 0.4122)],
        "Who is the president of the United States?": [(c1, 0.3891), (c2, 0.3433), (c3, 0.3200)],
        "What are the hotel check-in hours?": [(c1, 0.5620), (c3, 0.5326), (c2, 0.4348)],
    }
    captured_query: dict[str, str] = {}

    class _ScoreTableEmbedder:
        model_name = "BAAI/bge-small-en-v1.5"
        dimension = 384

        def embed_documents(self, texts):
            return [[0.0] * 384 for _ in texts]

        def embed_query(self, query):
            captured_query["value"] = query
            return [0.0] * 384

    class _ScoreTableVectorStore:
        collection_name = "calibrated_test"

        def similarity_search(self, query_embedding, top_k=5, document_id=None, page_number=None):
            rows = score_table[captured_query["value"]]
            hits = []
            for chunk, score in rows:
                if document_id is not None and chunk.document_id != document_id:
                    continue
                if page_number is not None and chunk.page_number != page_number:
                    continue
                hits.append(
                    VectorSearchHit(
                        chunk_id=chunk.id,
                        document_id=chunk.document_id,
                        chunk_index=chunk.chunk_index,
                        page_number=chunk.page_number,
                        filename=doc.filename,
                        file_type=doc.file_type,
                        chunk_text=chunk.chunk_text,
                        score=score,
                        distance=1.0 - score,
                    )
                )
            return hits[:top_k]

    from backend.app.services.embedding_service import get_embedding_service

    app.dependency_overrides[get_embedding_service] = lambda: _ScoreTableEmbedder()
    app.dependency_overrides[get_vector_store] = lambda: _ScoreTableVectorStore()

    # A. Relevant: student membership cost -> page 2 only, LLM called
    fake_llm_service.calls.clear()
    fake_llm_service.next_response = "Student membership costs ₹250 per year [Source 1]."
    resp_a = client.post(
        f"/api/documents/{doc.id}/ask",
        json={"question": "How much does student membership cost?", "top_k": 3},
    )
    assert resp_a.status_code == 200
    data_a = resp_a.json()
    assert data_a["insufficient_context"] is False
    assert data_a["used_llm"] is True
    assert "₹250 per year" in data_a["answer"]
    assert [c["page_number"] for c in data_a["citations"]] == [2]
    assert len(fake_llm_service.calls) == 1

    # B. Relevant: computer workshop -> page 3 only, LLM called
    fake_llm_service.calls.clear()
    fake_llm_service.next_response = "The workshop takes place Wednesday, 3 PM–4 PM [Source 1]."
    resp_b = client.post(
        f"/api/documents/{doc.id}/ask",
        json={"question": "When does the computer workshop take place?", "top_k": 3},
    )
    assert resp_b.status_code == 200
    data_b = resp_b.json()
    assert data_b["insufficient_context"] is False
    assert data_b["used_llm"] is True
    assert "Wednesday, 3 PM–4 PM" in data_b["answer"]
    assert [c["page_number"] for c in data_b["citations"]] == [3]
    assert len(fake_llm_service.calls) == 1

    # B2. Page filter preserved: asking workshop scoped to page 2 rejects page 2 (0.4122 < 0.58)
    fake_llm_service.calls.clear()
    resp_b_filtered = client.post(
        f"/api/documents/{doc.id}/ask",
        json={
            "question": "When does the computer workshop take place?",
            "page_number": 2,
            "top_k": 3,
        },
    )
    assert resp_b_filtered.status_code == 200
    assert resp_b_filtered.json()["insufficient_context"] is True
    assert resp_b_filtered.json()["used_llm"] is False
    assert resp_b_filtered.json()["citations"] == []
    assert len(fake_llm_service.calls) == 0

    # C. Unrelated: US President -> rejected before LLM call, zero citations, no [Source N]
    fake_llm_service.calls.clear()
    resp_c = client.post(
        f"/api/documents/{doc.id}/ask",
        json={"question": "Who is the president of the United States?", "top_k": 3},
    )
    assert resp_c.status_code == 200
    data_c = resp_c.json()
    assert data_c["insufficient_context"] is True
    assert data_c["used_llm"] is False
    assert data_c["model_name"] is None
    assert data_c["citations"] == []
    assert "[Source" not in data_c["answer"]
    assert len(fake_llm_service.calls) == 0

    # D. Borderline weak similarity (0.5620 < 0.58) -> rejected before LLM call
    fake_llm_service.calls.clear()
    resp_d = client.post(
        f"/api/documents/{doc.id}/ask",
        json={"question": "What are the hotel check-in hours?", "top_k": 3},
    )
    assert resp_d.status_code == 200
    data_d = resp_d.json()
    assert data_d["insufficient_context"] is True
    assert data_d["used_llm"] is False
    assert data_d["citations"] == []
    assert "[Source" not in data_d["answer"]
    assert len(fake_llm_service.calls) == 0

    get_settings.cache_clear()
