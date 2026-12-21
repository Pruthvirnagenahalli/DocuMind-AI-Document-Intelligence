from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class SummaryCreate(BaseModel):
    """Payload to store a summary record for a document."""

    summary_type: str = Field(default="brief", min_length=1, max_length=50)
    content: str = Field(min_length=1)
    model_name: str | None = Field(default=None, max_length=100)


class SummaryResponse(BaseModel):
    """Persisted document summary."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    document_id: UUID
    summary_type: str
    content: str
    model_name: str | None
    created_at: datetime
    updated_at: datetime
