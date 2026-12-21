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
