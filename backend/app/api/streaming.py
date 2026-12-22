from collections.abc import Iterator
import json
from typing import Any

from backend.app.services.llm_service import (
    LLMError,
    LLMModelNotFoundError,
    LLMTimeoutError,
    LLMUnavailableError,
)

STREAM_END = object()


def format_ndjson(payload: dict[str, Any]) -> str:
    """Serialize a streaming event dictionary as a single NDJSON line."""
    return json.dumps(payload, ensure_ascii=False) + "\n"


def next_stream_chunk(iterator: Iterator[str]) -> str | object:
    """Fetch the next chunk without raising StopIteration into asyncio futures."""
    return next(iterator, STREAM_END)


def close_stream_iterator(iterator: Iterator[str]) -> None:
    """Close a generator-based token iterator if it exposes a close() method."""
    closer = getattr(iterator, "close", None)
    if callable(closer):
        closer()


def llm_error_code(error: LLMError) -> str:
    """Map structured LLM exceptions to stable streaming error codes."""
    if isinstance(error, LLMTimeoutError):
        return "llm_timeout"
    if isinstance(error, LLMModelNotFoundError):
        return "llm_model_not_found"
    if isinstance(error, LLMUnavailableError):
        return "llm_unavailable"
    return "llm_error"
