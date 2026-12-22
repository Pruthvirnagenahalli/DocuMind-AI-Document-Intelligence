import json

import httpx
import pytest

from backend.app.services.llm_service import (
    LLMError,
    LLMModelNotFoundError,
    LLMTimeoutError,
    LLMUnavailableError,
    OllamaService,
)


def _mock_service(handler, model_name: str = "llama3.2:3b") -> OllamaService:
    return OllamaService(
        base_url="http://127.0.0.1:11434",
        model_name=model_name,
        timeout_seconds=10.0,
        health_timeout_seconds=2.0,
        num_ctx=2048,
        temperature=0.1,
        keep_alive="15m",
        transport=httpx.MockTransport(handler),
    )


def test_check_health_connected_and_model_missing():
    def _tags_ok(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": [{"name": "llama3.2:3b"}]})

    status_ok = _mock_service(_tags_ok).check_health()
    assert status_ok.ok is True
    assert status_ok.status == "connected"
    assert status_ok.model_available is True
    assert status_ok.available_models == ["llama3.2:3b"]

    status_missing = _mock_service(_tags_ok, model_name="qwen2.5:3b").check_health()
    assert status_missing.ok is False
    assert status_missing.status == "model_missing"
    assert status_missing.model_available is False


def test_check_health_unreachable_and_timeout():
    def _refused(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    def _timeout(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    unreachable = _mock_service(_refused).check_health()
    assert unreachable.ok is False
    assert unreachable.status == "unreachable"

    timed_out = _mock_service(_timeout).check_health()
    assert timed_out.ok is False
    assert timed_out.status == "timeout"


def test_chat_sends_expected_payload_and_returns_content():
    captured: dict = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": "  Cited answer [Source 1].  "}},
        )

    svc = _mock_service(_handler)
    reply = svc.chat(
        [{"role": "system", "content": "Rules"}, {"role": "user", "content": "Hi"}],
        num_predict=256,
    )

    assert reply == "Cited answer [Source 1]."
    assert captured["path"] == "/api/chat"
    assert captured["body"]["model"] == "llama3.2:3b"
    assert captured["body"]["stream"] is False
    assert captured["body"]["keep_alive"] == "15m"
    assert captured["body"]["options"] == {
        "temperature": 0.1,
        "num_ctx": 2048,
        "num_predict": 256,
    }
    svc.close()


def test_default_ollama_settings_and_pooled_client_lifecycle(monkeypatch):
    from backend.app.core.config import get_settings

    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("OLLAMA_NUM_CTX", raising=False)
    monkeypatch.delenv("OLLAMA_KEEP_ALIVE", raising=False)
    monkeypatch.delenv("OLLAMA_RAG_NUM_PREDICT", raising=False)
    monkeypatch.delenv("OLLAMA_SUMMARY_NUM_PREDICT", raising=False)
    monkeypatch.delenv("SUMMARY_MAX_CONTEXT_CHARS", raising=False)
    get_settings.cache_clear()
    try:
        settings = get_settings()
        assert settings.ollama_base_url == "http://127.0.0.1:11434"
        assert settings.ollama_num_ctx == 2048
        assert settings.ollama_keep_alive == "15m"
        assert settings.ollama_rag_num_predict == 256
        assert settings.ollama_summary_num_predict == 384
        assert settings.summary_max_context_chars == 6000
    finally:
        get_settings.cache_clear()

    def _ok(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": [{"name": "llama3.2:3b"}]})

    svc = _mock_service(_ok)
    c1 = svc._get_client()
    c2 = svc._get_client()
    assert c1 is c2
    assert not c1.is_closed
    svc.close()
    assert c1.is_closed


def test_chat_error_mapping():
    def _not_found(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'llama3.2:3b' not found"})

    def _refused(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    def _timeout(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    def _bad_json(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not-json")

    def _empty(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "   "}})

    with pytest.raises(LLMModelNotFoundError):
        _mock_service(_not_found).chat([{"role": "user", "content": "hi"}])
    with pytest.raises(LLMUnavailableError):
        _mock_service(_refused).chat([{"role": "user", "content": "hi"}])
    with pytest.raises(LLMTimeoutError):
        _mock_service(_timeout).chat([{"role": "user", "content": "hi"}])
    with pytest.raises(LLMError):
        _mock_service(_bad_json).chat([{"role": "user", "content": "hi"}])
    with pytest.raises(LLMError):
        _mock_service(_empty).chat([{"role": "user", "content": "hi"}])
    with pytest.raises(ValueError):
        _mock_service(_empty).chat([])
