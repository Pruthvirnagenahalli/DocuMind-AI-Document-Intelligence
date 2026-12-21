from pydantic import BaseModel


class DocumentUploadResponse(BaseModel):
    """Response returned after uploading and processing a document."""

    filename: str
    file_type: str
    extracted_text: str
    page_count: int
    chunk_count: int
    message: str
