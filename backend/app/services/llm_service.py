from collections.abc import Iterator
from dataclasses import dataclass
import json
import logging
import threading
from typing import Protocol

import httpx

from backend.app.core.config import get_settings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Base exception for LLM inference failures."""


class LLMUnavailableError(LLMError):
    """Raised when the Ollama server cannot be reached."""


class LLMTimeoutError(LLMError):
    """Raised when an Ollama request exceeds the configured timeout."""


class LLMModelNotFoundError(LLMError):
    """Raised when the configured model is not available in Ollama."""


@dataclass(frozen=True)
class LLMHealthStatus:
    """Health report for the configured local LLM backend."""

    ok: bool
    status: str
    model: str
    model_available: bool
    available_models: list[str]
    detail: str


class LLMBackend(Protocol):
    """Backend-agnostic chat completion interface."""

    @property
    def model_name(self) -> str: ...

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        num_ctx: int | None = None,
        num_predict: int | None = None,
    ) -> str: ...

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        num_ctx: int | None = None,
        num_predict: int | None = None,
    ) -> Iterator[str]: ...

    def check_health(self) -> LLMHealthStatus: ...


def _model_matches(target: str, available: list[str]) -> bool:
    """Check exact match or `:latest` match for a configured Ollama model tag."""
    if target in available:
        return True
    if ":" not in target and f"{target}:latest" in available:
        return True
    return False


class OllamaService:
    """REST client for a local Ollama server using the existing httpx package."""

    def __init__(
        self,
        base_url: str | None = None,
        model_name: str | None = None,
        timeout_seconds: float | None = None,
        health_timeout_seconds: float | None = None,
        num_ctx: int | None = None,
        temperature: float | None = None,
        keep_alive: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        settings = get_settings()
        self._base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self._model_name = model_name or settings.ollama_model
        self._timeout_seconds = (
            settings.ollama_timeout_seconds if timeout_seconds is None else timeout_seconds
        )
        self._health_timeout_seconds = (
            settings.ollama_health_timeout_seconds
            if health_timeout_seconds is None
            else health_timeout_seconds
        )
        self._num_ctx = settings.ollama_num_ctx if num_ctx is None else num_ctx
        self._temperature = (
            settings.ollama_temperature if temperature is None else temperature
        )
        self._keep_alive = (
            settings.ollama_keep_alive if keep_alive is None else keep_alive
        )
        self._transport = transport
        self._client_lock = threading.Lock()
        self._client: httpx.Client | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def keep_alive(self) -> str:
        return self._keep_alive

    def _get_client(self) -> httpx.Client:
        """Return a lazily initialized, reusable pooled httpx.Client."""
        if self._client is None or self._client.is_closed:
            with self._client_lock:
                if self._client is None or self._client.is_closed:
                    self._client = httpx.Client(
                        base_url=self._base_url,
                        timeout=self._timeout_seconds,
                        transport=self._transport,
                    )
        return self._client

    def close(self) -> None:
        """Close the underlying pooled httpx.Client."""
        with self._client_lock:
            if self._client is not None:
                if not self._client.is_closed:
                    self._client.close()
                self._client = None

    def list_models(self) -> list[str]:
        """Return installed model names from Ollama GET /api/tags."""
        try:
            response = self._get_client().get(
                "/api/tags",
                timeout=self._health_timeout_seconds,
            )
        except httpx.TimeoutException as error:
            raise LLMTimeoutError("Ollama server timed out while listing models.") from error
        except httpx.ConnectError as error:
            raise LLMUnavailableError("Ollama server is not reachable.") from error
        except httpx.RequestError as error:
            raise LLMUnavailableError(f"Failed to contact Ollama server: {error}") from error

        if response.status_code != 200:
            raise LLMError(
                f"Ollama /api/tags returned unexpected status {response.status_code}."
            )

        try:
            payload = response.json()
            models = payload.get("models", [])
            return [str(item["name"]) for item in models if isinstance(item, dict) and item.get("name")]
        except Exception as error:
            raise LLMError("Ollama returned malformed /api/tags response.") from error

    def check_health(self) -> LLMHealthStatus:
        """Check whether Ollama is reachable and the configured model is available."""
        try:
            available = self.list_models()
        except LLMTimeoutError:
            return LLMHealthStatus(
                ok=False,
                status="timeout",
                model=self._model_name,
                model_available=False,
                available_models=[],
                detail="Ollama server timed out.",
            )
        except LLMUnavailableError:
            return LLMHealthStatus(
                ok=False,
                status="unreachable",
                model=self._model_name,
                model_available=False,
                available_models=[],
                detail="Ollama server is unreachable.",
            )
        except LLMError as error:
            return LLMHealthStatus(
                ok=False,
                status="error",
                model=self._model_name,
                model_available=False,
                available_models=[],
                detail=str(error),
            )

        model_available = _model_matches(self._model_name, available)
        if not model_available:
            return LLMHealthStatus(
                ok=False,
                status="model_missing",
                model=self._model_name,
                model_available=False,
                available_models=available,
                detail=f"Model '{self._model_name}' is not installed in Ollama.",
            )

        return LLMHealthStatus(
            ok=True,
            status="connected",
            model=self._model_name,
            model_available=True,
            available_models=available,
            detail="Ollama server is reachable and model is ready.",
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        num_ctx: int | None = None,
        num_predict: int | None = None,
    ) -> str:
        """Send a non-streaming chat completion request to Ollama POST /api/chat."""
        if not messages:
            raise ValueError("Chat messages must not be empty.")

        options: dict[str, int | float] = {
            "temperature": self._temperature if temperature is None else temperature,
            "num_ctx": self._num_ctx if num_ctx is None else num_ctx,
        }
        if num_predict is not None:
            options["num_predict"] = num_predict

        payload = {
            "model": self._model_name,
            "messages": messages,
            "stream": False,
            "keep_alive": self._keep_alive,
            "options": options,
        }

        try:
            response = self._get_client().post(
                "/api/chat",
                json=payload,
                timeout=self._timeout_seconds,
            )
        except httpx.TimeoutException as error:
            logger.warning("Ollama chat request timed out for model %s", self._model_name)
            raise LLMTimeoutError(
                f"Ollama request timed out after {self._timeout_seconds}s."
            ) from error
        except httpx.ConnectError as error:
            logger.warning("Ollama server unreachable at %s", self._base_url)
            raise LLMUnavailableError(
                "Ollama server is not reachable. Ensure Ollama is running."
            ) from error
        except httpx.RequestError as error:
            logger.exception("Ollama request failed.")
            raise LLMUnavailableError(f"Failed to contact Ollama server: {error}") from error

        if response.status_code == 404:
            raise LLMModelNotFoundError(
                f"Model '{self._model_name}' is not available in Ollama."
            )

        if response.status_code != 200:
            error_detail = ""
            try:
                error_detail = str(response.json().get("error", ""))
            except Exception:
                error_detail = response.text[:200]

            if "not found" in error_detail.lower():
                raise LLMModelNotFoundError(
                    f"Model '{self._model_name}' is not available in Ollama."
                )

            raise LLMError(
                f"Ollama /api/chat returned status {response.status_code}: {error_detail}".strip()
            )

        try:
            data = response.json()
            content = data["message"]["content"]
        except Exception as error:
            logger.exception("Malformed response from Ollama /api/chat.")
            raise LLMError("Ollama returned a malformed chat response.") from error

        if not isinstance(content, str) or not content.strip():
            raise LLMError("Ollama returned an empty response.")

        return content.strip()

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        num_ctx: int | None = None,
        num_predict: int | None = None,
    ) -> Iterator[str]:
        """Stream generated text chunks from Ollama POST /api/chat (stream=True)."""
        if not messages:
            raise ValueError("Chat messages must not be empty.")

        options: dict[str, int | float] = {
            "temperature": self._temperature if temperature is None else temperature,
            "num_ctx": self._num_ctx if num_ctx is None else num_ctx,
        }
        if num_predict is not None:
            options["num_predict"] = num_predict

        payload = {
            "model": self._model_name,
            "messages": messages,
            "stream": True,
            "keep_alive": self._keep_alive,
            "options": options,
        }

        emitted_any = False
        try:
            with self._get_client().stream(
                "POST",
                "/api/chat",
                json=payload,
                timeout=self._timeout_seconds,
            ) as response:
                if response.status_code == 404:
                    raise LLMModelNotFoundError(
                        f"Model '{self._model_name}' is not available in Ollama."
                    )

                if response.status_code != 200:
                    response.read()
                    error_detail = ""
                    try:
                        error_detail = str(response.json().get("error", ""))
                    except Exception:
                        error_detail = response.text[:200]

                    if "not found" in error_detail.lower():
                        raise LLMModelNotFoundError(
                            f"Model '{self._model_name}' is not available in Ollama."
                        )

                    raise LLMError(
                        f"Ollama /api/chat returned status {response.status_code}: {error_detail}".strip()
                    )

                for line in response.iter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError as error:
                        logger.warning("Malformed NDJSON line from Ollama stream.")
                        raise LLMError(
                            "Ollama returned a malformed streaming response."
                        ) from error

                    if not isinstance(data, dict):
                        raise LLMError("Ollama returned a malformed streaming response.")

                    if data.get("error"):
                        detail = str(data["error"])
                        if "not found" in detail.lower():
                            raise LLMModelNotFoundError(
                                f"Model '{self._model_name}' is not available in Ollama."
                            )
                        raise LLMError(f"Ollama stream error: {detail}")

                    chunk = (data.get("message") or {}).get("content", "")
                    if isinstance(chunk, str) and chunk:
                        emitted_any = True
                        yield chunk

                    if data.get("done") is True:
                        break
        except httpx.TimeoutException as error:
            logger.warning("Ollama stream timed out for model %s", self._model_name)
            raise LLMTimeoutError(
                f"Ollama stream timed out after {self._timeout_seconds}s."
            ) from error
        except httpx.ConnectError as error:
            logger.warning("Ollama server unreachable at %s", self._base_url)
            raise LLMUnavailableError(
                "Ollama server is not reachable. Ensure Ollama is running."
            ) from error
        except httpx.RequestError as error:
            logger.exception("Ollama streaming request failed.")
            raise LLMUnavailableError(f"Failed to contact Ollama server: {error}") from error

        if not emitted_any:
            raise LLMError("Ollama returned an empty response.")


_llm_lock = threading.Lock()
_llm_service: OllamaService | None = None


def get_llm_service() -> LLMBackend:
    """Return a lazily created singleton OllamaService."""
    global _llm_service
    if _llm_service is None:
        with _llm_lock:
            if _llm_service is None:
                _llm_service = OllamaService()
    return _llm_service


def reset_llm_service() -> None:
    """Close and clear the cached LLM service singleton (useful for tests/shutdown)."""
    global _llm_service
    with _llm_lock:
        if _llm_service is not None:
            _llm_service.close()
            _llm_service = None
