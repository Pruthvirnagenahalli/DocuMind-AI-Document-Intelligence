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


class CitationItem(BaseModel):
    """Grounded citation referencing a persisted PostgreSQL document chunk."""

    source_index: int
    chunk_id: UUID
    document_id: UUID
    filename: str
    file_type: str
    page_number: int
    chunk_index: int
    score: float
    excerpt: str


class AskRequest(BaseModel):
    """Request payload for Retrieval-Augmented Generation Q&A."""

    question: str = Field(min_length=1)
    session_id: UUID | None = None
    document_id: UUID | None = None
    page_number: int | None = Field(default=None, ge=1)
    top_k: int | None = Field(default=None, ge=1, le=20)


class DocumentAskRequest(BaseModel):
    """Request payload for document-scoped RAG Q&A."""

    question: str = Field(min_length=1)
    session_id: UUID | None = None
    page_number: int | None = Field(default=None, ge=1)
    top_k: int | None = Field(default=None, ge=1, le=20)


class AskResponse(BaseModel):
    """Grounded answer with verified citations and persisted chat references."""

    session_id: UUID
    user_message_id: UUID
    assistant_message_id: UUID
    question: str
    answer: str
    citations: list[CitationItem]
    used_llm: bool
    insufficient_context: bool
    model_name: str | None
