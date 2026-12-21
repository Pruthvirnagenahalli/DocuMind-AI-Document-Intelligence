
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

import anyio
from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.app.core.config import get_settings
from backend.app.schemas.document import DocumentUploadResponse
from backend.app.services.document_processor import (
    create_document_chunks,
    extract_document_pages,
)

logger = logging.getLogger(__name__)

router = APIRouter()


def _validate_file_content(extension: str, content: bytes) -> None:
    """Perform lightweight signature checks matching the claimed extension."""

    if extension == ".pdf" and not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file does not appear to be a valid PDF.",
        )

    if extension == ".docx" and not content.startswith(b"PK\x03\x04"):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file does not appear to be a valid DOCX.",
        )

    if extension == ".txt" and b"\x00" in content[:8192]:
        raise HTTPException(
            status_code=400,
            detail="The uploaded TXT file contains binary data.",
        )


def _process_document(
    file_path: str,
    extension: str,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[str, int, int]:
    """Extract pages, assemble text, and create chunks synchronously."""

    pages = extract_document_pages(file_path)

    if not pages:
        return "", 0, 0

    if extension == ".pdf":
        extracted_text = "\n\n".join(
            f"--- Page {page['page_number']} ---\n{page['text']}"
            for page in pages
        )
    else:
        extracted_text = "\n\n".join(page["text"] for page in pages)

    chunks = create_document_chunks(
        pages,
        chunk_size=chunk_size,
        overlap=chunk_overlap,
    )

    return extracted_text, len(pages), len(chunks)


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload a document, extract its text, and prepare page-aware chunks."""

    settings = get_settings()
    extension = Path(file.filename or "").suffix.lower()

    if extension not in settings.allowed_extensions_set:
        raise HTTPException(
            status_code=400,
            detail="Only PDF, DOCX and TXT files are supported.",
        )

    max_size = settings.max_file_size_bytes
    content = await file.read(max_size + 1)

    if len(content) > max_size:
        raise HTTPException(
            status_code=413,
            detail=f"File size must not exceed {settings.max_file_size_mb} MB.",
        )

    if not content:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    _validate_file_content(extension, content)

    temporary_path = None

    try:
        with NamedTemporaryFile(
            suffix=extension,
            delete=False,
        ) as temporary_file:
            temporary_file.write(content)
            temporary_path = Path(temporary_file.name)

        extracted_text, page_count, chunk_count = await anyio.to_thread.run_sync(
            _process_document,
            str(temporary_path),
            extension,
            settings.chunk_size,
            settings.chunk_overlap,
        )

        if not extracted_text.strip():
            raise HTTPException(
                status_code=422,
                detail="No readable text was found.",
            )

        return DocumentUploadResponse(
            filename=file.filename or f"document{extension}",
            file_type=extension,
            extracted_text=extracted_text,
            page_count=page_count,
            chunk_count=chunk_count,
            message="Document processed successfully.",
        )

    except HTTPException:
        raise

    except ValueError as error:
        logger.warning("Document validation failed for %s: %s", file.filename, error)
        raise HTTPException(
            status_code=422,
            detail=str(error),
        )

    except Exception:
        logger.exception("Failed to process uploaded document: %s", file.filename)
        raise HTTPException(
            status_code=422,
            detail="Unable to process this document.",
        )

    finally:
        await file.close()

        if temporary_path and temporary_path.exists():
            try:
                temporary_path.unlink()
            except OSError:
                logger.warning("Could not delete temporary file: %s", temporary_path)
