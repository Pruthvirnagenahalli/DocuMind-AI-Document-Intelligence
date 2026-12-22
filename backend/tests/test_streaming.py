from io import BytesIO
import json
from uuid import UUID, uuid4

import httpx
import pytest
from reportlab.pdfgen import canvas
from sqlalchemy import select

from backend.app.main import app
from backend.app.models import ChatMessage, ChatSession, Summary
from backend.app.services.llm_service import (
    LLMError,
    LLMHealthStatus,
    LLMModelNotFoundError,
    LLMTimeoutError,
    LLMUnavailableError,
    OllamaService,
    get_llm_service,
)
from backend.app.services.rag_service import INSUFFICIENT_CONTEXT_ANSWER


def _parse_ndjson(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _build_pdf_bytes(pages: list[str]) -> bytes:
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer)
    for text in pages:
        pdf.drawString(72, 720, text)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def test_ollama_stream_chat_parses_tokens_and_errors():
    captured: dict = {}

    def _ok_stream(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        lines = [
            json.dumps({"message": {"content": "Hello "}, "done": False}),
            json.dumps({"message": {"content": "world."}, "done": False}),
            json.dumps({"message": {"content": ""}, "done": True}),
        ]
        return httpx.Response(200, text="\n".join(lines) + "\n")

    svc = OllamaService(
        base_url="http://127.0.0.1:11434",
        model_name="llama3.2:3b",
        keep_alive="15m",
        num_ctx=2048,
        transport=httpx.MockTransport(_ok_stream),
    )
    chunks = list(svc.stream_chat([{"role": "user", "content": "hi"}], num_predict=128))
    assert chunks == ["Hello ", "world."]
    assert captured["body"]["stream"] is True
    assert captured["body"]["keep_alive"] == "15m"
    assert captured["body"]["options"]["num_predict"] == 128
    svc.close()

    def _mid_stream_error(_request: httpx.Request) -> httpx.Response:
        lines = [
            json.dumps({"message": {"content": "Part "}, "done": False}),
            json.dumps({"error": "runner crashed"}),
        ]
        return httpx.Response(200, text="\n".join(lines) + "\n")

    err_svc = OllamaService(transport=httpx.MockTransport(_mid_stream_error))
    gen = err_svc.stream_chat([{"role": "user", "content": "hi"}])
    assert next(gen) == "Part "
    with pytest.raises(LLMError, match="runner crashed"):
        next(gen)
    err_svc.close()

    def _model_404(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model not found"})

    nf_svc = OllamaService(transport=httpx.MockTransport(_model_404))
    with pytest.raises(LLMModelNotFoundError):
        list(nf_svc.stream_chat([{"role": "user", "content": "hi"}]))
    nf_svc.close()

    def _timeout(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    to_svc = OllamaService(transport=httpx.MockTransport(_timeout))
    with pytest.raises(LLMTimeoutError):
        list(to_svc.stream_chat([{"role": "user", "content": "hi"}]))
    to_svc.close()

    def _conn_err(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    un_svc = OllamaService(transport=httpx.MockTransport(_conn_err))
    with pytest.raises(LLMUnavailableError):
        list(un_svc.stream_chat([{"role": "user", "content": "hi"}]))
    un_svc.close()


def test_chat_ask_stream_tokens_citations_history_and_ordering(
    client, db_session, fake_llm_service
):
    fake_llm_service.next_response = "Student membership costs Rs. 250 [Source 1]."
    pdf_bytes = _build_pdf_bytes(
        [
            "Greenfield Community Library overview on page one.",
            "Student membership costs Rs. 250 per year.",
        ]
    )
    upload = client.post(
        "/api/documents/upload",
        files={"file": ("lib.pdf", pdf_bytes, "application/pdf")},
    )
    doc_id = upload.json()["id"]

    with client.stream(
        "POST",
        f"/api/documents/{doc_id}/ask/stream",
        json={"question": "How much is student membership?", "top_k": 2},
    ) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/x-ndjson")
        events = _parse_ndjson("".join(resp.iter_text()))

    assert events[0]["type"] == "meta"
    assert events[0]["used_llm"] is True
    assert events[0]["insufficient_context"] is False
    tokens = [e["content"] for e in events if e["type"] == "token"]
    assert len(tokens) > 1
    assert "".join(tokens) == fake_llm_service.next_response

    done = events[-1]
    assert done["type"] == "done"
    assert done["answer"] == fake_llm_service.next_response
    assert len(done["citations"]) == 2
    assert done["citations"][0]["document_id"] == doc_id
    session_id = done["session_id"]

    # Follow-up turn via /api/chat/ask/stream preserves history & ordering
    fake_llm_service.next_response = "Page two lists the membership fee [Source 1]."
    with client.stream(
        "POST",
        "/api/chat/ask/stream",
        json={"session_id": session_id, "question": "Which page mentions it?"},
    ) as resp2:
        assert resp2.status_code == 200
        events2 = _parse_ndjson("".join(resp2.iter_text()))
    assert events2[-1]["type"] == "done"

    msgs = db_session.scalars(
        select(ChatMessage)
        .where(ChatMessage.session_id == UUID(session_id))
        .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
    ).all()
    assert [m.role for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert msgs[1].citations[0]["chunk_id"] == done["citations"][0]["chunk_id"]


def test_chat_ask_stream_insufficient_context_skips_llm(
    client, db_session, fake_llm_service
):
    with client.stream(
        "POST",
        "/api/chat/ask/stream",
        json={"question": "Who is the president of the United States?"},
    ) as resp:
        assert resp.status_code == 200
        events = _parse_ndjson("".join(resp.iter_text()))

    assert events[0]["type"] == "meta"
    assert events[0]["insufficient_context"] is True
    assert events[0]["used_llm"] is False
    assert events[0]["citations"] == []
    assert events[1] == {"type": "token", "content": INSUFFICIENT_CONTEXT_ANSWER}
    assert events[-1]["type"] == "done"
    assert events[-1]["citations"] == []
    assert len(fake_llm_service.calls) == 0


def test_chat_ask_stream_error_and_cancellation_do_not_persist(client, db_session):
    client.post(
        "/api/documents/upload",
        files={"file": ("doc.txt", b"Important contract clause details.", "text/plain")},
    )

    closed = {"called": False}

    class _MidStreamFailLLM:
        model_name = "llama3.2:3b"

        def stream_chat(self, _messages, **_kwargs):
            try:
                yield "Partial "
                raise LLMError("Ollama failed mid-stream")
            finally:
                closed["called"] = True

        def chat(self, _messages, **_kwargs):
            raise LLMError("fail")

        def check_health(self):
            return LLMHealthStatus(False, "error", self.model_name, False, [], "fail")

    app.dependency_overrides[get_llm_service] = lambda: _MidStreamFailLLM()
    with client.stream(
        "POST",
        "/api/chat/ask/stream",
        json={"question": "What is the contract clause?"},
    ) as resp:
        events = _parse_ndjson("".join(resp.iter_text()))

    assert closed["called"] is True
    assert any(e["type"] == "token" and e["content"] == "Partial " for e in events)
    assert events[-1]["type"] == "error"
    assert events[-1]["code"] == "llm_error"
    assert db_session.scalars(select(ChatSession)).all() == []
    assert db_session.scalars(select(ChatMessage)).all() == []


def test_stream_generator_closes_ollama_stream_on_cancel(db_session):
    """Direct unit check verifying iterator close() runs on early stream termination."""
    from backend.app.api.streaming import close_stream_iterator

    closed = {"flag": False}

    def _gen():
        try:
            yield "tok1"
            yield "tok2"
        finally:
            closed["flag"] = True

    it = _gen()
    assert next(it) == "tok1"
    close_stream_iterator(it)
    assert closed["flag"] is True


def test_summarize_stream_success_error_and_404(client, db_session, fake_llm_service):
    fake_llm_service.next_response = "First summary sentence. Second sentence."
    doc_id = client.post(
        "/api/documents/upload",
        files={"file": ("sum.txt", b"Source text for streaming summary.", "text/plain")},
    ).json()["id"]

    with client.stream(
        "POST",
        f"/api/documents/{doc_id}/summarize/stream",
        json={"summary_type": "brief"},
    ) as resp:
        assert resp.status_code == 200
        events = _parse_ndjson("".join(resp.iter_text()))

    assert events[0]["type"] == "meta"
    assert events[0]["summary_type"] == "brief"
    tokens = [e["content"] for e in events if e["type"] == "token"]
    assert "".join(tokens) == fake_llm_service.next_response
    assert events[-1]["type"] == "done"
    assert events[-1]["summary"]["content"] == fake_llm_service.next_response
    assert len(db_session.scalars(select(Summary)).all()) == 1

    assert client.post(
        f"/api/documents/{uuid4()}/summarize/stream",
        json={"summary_type": "brief"},
    ).status_code == 404

    class _FailSummaryLLM:
        model_name = "llama3.2:3b"

        def stream_chat(self, _messages, **_kwargs):
            yield "Incomplete "
            raise LLMUnavailableError("Ollama disconnected")

        def chat(self, _messages, **_kwargs):
            raise LLMUnavailableError("down")

        def check_health(self):
            return LLMHealthStatus(False, "unreachable", self.model_name, False, [], "down")

    app.dependency_overrides[get_llm_service] = lambda: _FailSummaryLLM()
    with client.stream(
        "POST",
        f"/api/documents/{doc_id}/summarize/stream",
        json={"summary_type": "detailed"},
    ) as resp_err:
        err_events = _parse_ndjson("".join(resp_err.iter_text()))

    assert err_events[-1]["type"] == "error"
    assert err_events[-1]["code"] == "llm_unavailable"
    # Only the first successful summary exists in PostgreSQL.
    assert len(db_session.scalars(select(Summary)).all()) == 1
