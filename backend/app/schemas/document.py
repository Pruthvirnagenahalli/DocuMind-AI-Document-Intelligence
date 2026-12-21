from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class DocumentUploadResponse(BaseModel):
    """Response returned after uploading, processing, and persisting a document."""

    id: UUID
    filename: str
    file_type: str
    file_size_bytes: int
    extracted_text: str
    page_count: int
    chunk_count: int
    status: str
    created_at: datetime
    message: str


class DocumentListItem(BaseModel):
    """Lightweight document metadata returned by listing endpoints."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    filename: str
    file_type: str
    file_size_bytes: int
    content_sha256: str
    page_count: int
    chunk_count: int
    status: str
    created_at: datetime
    updated_at: datetime


class DocumentDetailResponse(DocumentListItem):
    """Full document record including extracted text."""

    extracted_text: str


class PaginatedDocumentsResponse(BaseModel):
    """Paginated listing of persisted documents."""

    items: list[DocumentListItem]
    total: int
    skip: int
    limit: int


class DocumentChunkResponse(BaseModel):
    """Persisted text chunk belonging to a document."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    document_id: UUID
    chunk_index: int
    page_number: int
    chunk_text: str
    word_count: int
    created_at: datetime
