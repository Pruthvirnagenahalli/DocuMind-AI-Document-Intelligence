from io import BytesIO
from uuid import uuid4

from reportlab.pdfgen import canvas
from sqlalchemy import select

from backend.app.models import ChatMessage, ChatSession, DocumentChunk, Summary


def _build_multipage_pdf_bytes() -> bytes:
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer)
    pdf.drawString(72, 720, "First page intelligence content")
    pdf.showPage()
    pdf.drawString(72, 720, "Second page summary content")
    pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def test_upload_persists_document_and_chunks_and_crud(client, db_session):
    upload_resp = client.post(
        "/api/documents/upload",
        files={"file": ("multi.pdf", _build_multipage_pdf_bytes(), "application/pdf")},
    )
    assert upload_resp.status_code == 200
    uploaded = upload_resp.json()
    doc_id = uploaded["id"]
    assert uploaded["page_count"] == 2
    assert uploaded["chunk_count"] == 2
    assert uploaded["status"] == "processed"

    # List endpoint with pagination
    list_resp = client.get("/api/documents?skip=0&limit=10")
    assert list_resp.status_code == 200
    listed = list_resp.json()
    assert listed["total"] == 1
    assert listed["items"][0]["id"] == doc_id
    assert "extracted_text" not in listed["items"][0]

    # Detail endpoint
    detail_resp = client.get(f"/api/documents/{doc_id}")
    assert detail_resp.status_code == 200
    assert "First page intelligence content" in detail_resp.json()["extracted_text"]

    # Chunks endpoint (all + page filter)
    all_chunks = client.get(f"/api/documents/{doc_id}/chunks")
    assert all_chunks.status_code == 200
    chunks_data = all_chunks.json()
    assert len(chunks_data) == 2
    assert [c["chunk_index"] for c in chunks_data] == [0, 1]
    assert [c["page_number"] for c in chunks_data] == [1, 2]

    page2_chunks = client.get(f"/api/documents/{doc_id}/chunks?page_number=2")
    assert page2_chunks.status_code == 200
    assert len(page2_chunks.json()) == 1
    assert "Second page summary content" in page2_chunks.json()[0]["chunk_text"]

    # Delete cascades chunks
    delete_resp = client.delete(f"/api/documents/{doc_id}")
    assert delete_resp.status_code == 204
    assert client.get(f"/api/documents/{doc_id}").status_code == 404
    assert db_session.scalars(select(DocumentChunk)).all() == []


def test_summaries_crud_and_404s(client, db_session):
    missing_id = uuid4()
    assert client.get(f"/api/documents/{missing_id}/summaries").status_code == 404
    assert (
        client.post(
            f"/api/documents/{missing_id}/summaries",
            json={"content": "Nope"},
        ).status_code
        == 404
    )

    doc_id = client.post(
        "/api/documents/upload",
        files={"file": ("doc.txt", b"DocuMind summary test text", "text/plain")},
    ).json()["id"]

    create_resp = client.post(
        f"/api/documents/{doc_id}/summaries",
        json={
            "summary_type": "detailed",
            "content": "A detailed summary.",
            "model_name": "llama3.2",
        },
    )
    assert create_resp.status_code == 201
    summary_id = create_resp.json()["id"]
    assert create_resp.json()["summary_type"] == "detailed"

    list_resp = client.get(f"/api/documents/{doc_id}/summaries")
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 1

    del_resp = client.delete(f"/api/documents/{doc_id}/summaries/{summary_id}")
    assert del_resp.status_code == 204
    assert client.delete(f"/api/documents/{doc_id}/summaries/{summary_id}").status_code == 404
    assert db_session.scalars(select(Summary)).all() == []


def test_chat_sessions_and_messages_crud(client, db_session):
    # Invalid document_id rejected
    assert (
        client.post(
            "/api/chat/sessions",
            json={"document_id": str(uuid4()), "title": "Bad"},
        ).status_code
        == 404
    )

    doc_id = client.post(
        "/api/documents/upload",
        files={"file": ("chat.txt", b"Context for chat persistence", "text/plain")},
    ).json()["id"]

    s_doc = client.post(
        "/api/chat/sessions",
        json={"document_id": doc_id, "title": "Doc chat"},
    )
    assert s_doc.status_code == 201
    session_id = s_doc.json()["id"]

    s_global = client.post("/api/chat/sessions", json={"title": "Global chat"})
    assert s_global.status_code == 201

    assert len(client.get("/api/chat/sessions").json()) == 2
    assert len(client.get(f"/api/chat/sessions?document_id={doc_id}").json()) == 1
    assert client.get(f"/api/chat/sessions/{session_id}").status_code == 200

    # Messages
    m1 = client.post(
        f"/api/chat/sessions/{session_id}/messages",
        json={"role": "user", "content": "Hello"},
    )
    assert m1.status_code == 201
    m2 = client.post(
        f"/api/chat/sessions/{session_id}/messages",
        json={
            "role": "assistant",
            "content": "Hi there!",
            "citations": [{"page_number": 1, "chunk_index": 0}],
        },
    )
    assert m2.status_code == 201

    bad_role = client.post(
        f"/api/chat/sessions/{session_id}/messages",
        json={"role": "tool", "content": "Invalid"},
    )
    assert bad_role.status_code == 422

    msgs = client.get(f"/api/chat/sessions/{session_id}/messages")
    assert msgs.status_code == 200
    assert [m["role"] for m in msgs.json()] == ["user", "assistant"]
    assert msgs.json()[1]["citations"] == [{"page_number": 1, "chunk_index": 0}]

    # Delete session cascades messages
    assert client.delete(f"/api/chat/sessions/{session_id}").status_code == 204
    assert client.get(f"/api/chat/sessions/{session_id}").status_code == 404
    assert db_session.scalars(select(ChatMessage)).all() == []
    assert len(db_session.scalars(select(ChatSession)).all()) == 1


def test_health_db_endpoint(client, monkeypatch):
    monkeypatch.setattr("backend.app.main.check_db_connection", lambda: (True, "connected"))
    ok_resp = client.get("/health/db")
    assert ok_resp.status_code == 200
    assert ok_resp.json() == {"status": "ok", "database": "connected"}

    monkeypatch.setattr("backend.app.main.check_db_connection", lambda: (False, "OperationalError"))
    err_resp = client.get("/health/db")
    assert err_resp.status_code == 503
    assert err_resp.json()["database"] == "unreachable"
