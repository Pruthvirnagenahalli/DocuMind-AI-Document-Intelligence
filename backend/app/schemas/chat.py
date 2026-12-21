from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ChatSessionCreate(BaseModel):
    """Payload to create a new chat session."""

    document_id: UUID | None = None
    title: str | None = Field(default=None, max_length=255)


class ChatSessionResponse(BaseModel):
    """Persisted chat session."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    document_id: UUID | None
    title: str | None
    created_at: datetime
    updated_at: datetime


class ChatMessageCreate(BaseModel):
    """Payload to persist a chat message."""

    role: Literal["user", "assistant", "system"]
    content: str = Field(min_length=1)
    citations: list[dict[str, Any]] | None = None


class ChatMessageResponse(BaseModel):
    """Persisted chat message."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    session_id: UUID
    role: str
    content: str
    citations: list[dict[str, Any]] | None
    created_at: datetime
