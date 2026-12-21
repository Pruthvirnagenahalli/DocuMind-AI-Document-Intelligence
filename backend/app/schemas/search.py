from uuid import UUID

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    """Semantic similarity search request."""

    query: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=50)
    document_id: UUID | None = None
    page_number: int | None = Field(default=None, ge=1)


class SearchResultItem(BaseModel):
    """Single semantic search result hydrated from PostgreSQL."""

    chunk_id: UUID
    document_id: UUID
    filename: str
    file_type: str
    page_number: int
    chunk_index: int
    chunk_text: str
    score: float


class SearchResponse(BaseModel):
    """Response returned by semantic similarity search."""

    query: str
    results: list[SearchResultItem]
    total_results: int


class ReindexResponse(BaseModel):
    """Response returned after reindexing a document's vectors."""

    document_id: UUID
    indexed_chunks: int
    status: str
    message: str
