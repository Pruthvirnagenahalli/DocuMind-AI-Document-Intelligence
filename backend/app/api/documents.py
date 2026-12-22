
import hashlib
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import UUID

import anyio
from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, Response, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session, defer

from backend.app.api.chat import execute_rag_ask, stream_rag_ask
from backend.app.core.config import get_settings
from backend.app.database.session import get_db
from backend.app.models import Document, DocumentChunk
from backend.app.schemas.chat import AskResponse, DocumentAskRequest
from backend.app.schemas.document import (
    DocumentChunkResponse,
    DocumentDetailResponse,
    DocumentListItem,
    DocumentUploadResponse,
    PaginatedDocumentsResponse,
)
from backend.app.schemas.search import ReindexResponse
from backend.app.services.document_processor import (
    create_document_chunks,
    extract_document_pages,
)
from backend.app.services.embedding_service import (
    EmbeddingBackend,
    get_embedding_service,
)
from backend.app.services.llm_service import LLMBackend, get_llm_service
from backend.app.services.vector_store import (
    ChromaVectorStore,
    VectorStoreError,
    get_vector_store,
)

logger = logging.getLogger(__name__)

router = APIRouter()


def _embed_and_index_payload(
    document_id: UUID,
    filename: str,
    file_type: str,
    chunk_payload: list[dict],
    embedding_service: EmbeddingBackend,
    vector_store: ChromaVectorStore,
) -> int:
    """Thread-safe embedding + ChromaDB upsert helper (no DB Session access)."""
    if not chunk_payload:
        vector_store.delete_document_vectors(document_id)
        return 0

    texts = [item["chunk_text"] for item in chunk_payload]
    embeddings = embedding_service.embed_documents(texts)
    return vector_store.index_document_chunks(
        document_id=document_id,
        filename=filename,
        file_type=file_type,
        chunks=chunk_payload,
        embeddings=embeddings,
    )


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
) -> tuple[str, int, list[dict]]:
    """Extract pages, assemble text, and create chunks synchronously."""

    pages = extract_document_pages(file_path)

    if not pages:
        return "", 0, []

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

    return extracted_text, len(pages), chunks


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    embedding_service: EmbeddingBackend = Depends(get_embedding_service),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
):
    """Upload a document, persist to PostgreSQL, and index vectors in ChromaDB."""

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

        extracted_text, page_count, chunks = await anyio.to_thread.run_sync(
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

        filename = file.filename or f"document{extension}"
        content_sha256 = hashlib.sha256(content).hexdigest()

        document = Document(
            filename=filename,
            file_type=extension,
            file_size_bytes=len(content),
            content_sha256=content_sha256,
            extracted_text=extracted_text,
            page_count=page_count,
            chunk_count=len(chunks),
            status="processed",
        )
        db.add(document)
        db.flush()

        chunk_records = [
            DocumentChunk(
                document_id=document.id,
                chunk_index=index,
                page_number=chunk["page_number"],
                chunk_text=chunk["chunk_text"],
                word_count=len(chunk["chunk_text"].split()),
            )
            for index, chunk in enumerate(chunks)
        ]
        if chunk_records:
            db.add_all(chunk_records)

        db.commit()
        db.refresh(document)

        chunk_payload = [
            {
                "id": record.id,
                "chunk_index": record.chunk_index,
                "page_number": record.page_number,
                "chunk_text": record.chunk_text,
            }
            for record in chunk_records
        ]

        try:
            await anyio.to_thread.run_sync(
                _embed_and_index_payload,
                document.id,
                document.filename,
                document.file_type,
                chunk_payload,
                embedding_service,
                vector_store,
            )
            document.status = "indexed"
            message = "Document processed and indexed successfully."
        except Exception:
            logger.exception(
                "Vector indexing failed for uploaded document %s; preserving DB record.",
                document.id,
            )
            document.status = "indexing_failed"
            message = (
                "Document processed and saved, but vector indexing failed. "
                "Retry via POST /api/documents/{id}/reindex."
            )

        db.commit()
        db.refresh(document)

        return DocumentUploadResponse(
            id=document.id,
            filename=document.filename,
            file_type=document.file_type,
            file_size_bytes=document.file_size_bytes,
            extracted_text=document.extracted_text,
            page_count=document.page_count,
            chunk_count=document.chunk_count,
            status=document.status,
            created_at=document.created_at,
            message=message,
        )

    except HTTPException:
        raise

    except ValueError as error:
        db.rollback()
        logger.warning("Document validation failed for %s: %s", file.filename, error)
        raise HTTPException(
            status_code=422,
            detail=str(error),
        )

    except Exception:
        db.rollback()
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


@router.get("", response_model=PaginatedDocumentsResponse)
def list_documents(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    """List persisted documents ordered newest first."""

    total = db.scalar(select(func.count()).select_from(Document)) or 0
    documents = db.scalars(
        select(Document)
        .options(defer(Document.extracted_text))
        .order_by(Document.created_at.desc(), Document.id.desc())
        .offset(skip)
        .limit(limit)
    ).all()

    return PaginatedDocumentsResponse(
        items=[DocumentListItem.model_validate(doc) for doc in documents],
        total=total,
        skip=skip,
        limit=limit,
    )


@router.get("/{document_id}", response_model=DocumentDetailResponse)
def get_document(
    document_id: UUID,
    db: Session = Depends(get_db),
):
    """Retrieve full details for a single persisted document."""

    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    return document


@router.get("/{document_id}/chunks", response_model=list[DocumentChunkResponse])
def list_document_chunks(
    document_id: UUID,
    page_number: int | None = Query(default=None, ge=1),
    db: Session = Depends(get_db),
):
    """List persisted text chunks for a document, optionally filtered by page."""

    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    stmt = select(DocumentChunk).where(DocumentChunk.document_id == document_id)
    if page_number is not None:
        stmt = stmt.where(DocumentChunk.page_number == page_number)
    stmt = stmt.order_by(DocumentChunk.chunk_index.asc())

    return db.scalars(stmt).all()


@router.post("/{document_id}/reindex", response_model=ReindexResponse)
async def reindex_document_endpoint(
    document_id: UUID,
    db: Session = Depends(get_db),
    embedding_service: EmbeddingBackend = Depends(get_embedding_service),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
):
    """Re-embed and replace vectors for a document from PostgreSQL chunks."""

    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    chunk_records = db.scalars(
        select(DocumentChunk)
        .where(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.chunk_index.asc())
    ).all()

    chunk_payload = [
        {
            "id": record.id,
            "chunk_index": record.chunk_index,
            "page_number": record.page_number,
            "chunk_text": record.chunk_text,
        }
        for record in chunk_records
    ]

    try:
        indexed_count = await anyio.to_thread.run_sync(
            _embed_and_index_payload,
            document.id,
            document.filename,
            document.file_type,
            chunk_payload,
            embedding_service,
            vector_store,
        )
        document.status = "indexed"
        db.commit()
        db.refresh(document)
        return ReindexResponse(
            document_id=document.id,
            indexed_chunks=indexed_count,
            status=document.status,
            message="Document reindexed successfully.",
        )
    except Exception:
        logger.exception("Reindexing failed for document %s", document_id)
        document.status = "indexing_failed"
        db.commit()
        raise HTTPException(
            status_code=503,
            detail="Failed to reindex document vectors.",
        )


@router.post("/{document_id}/ask", response_model=AskResponse)
async def ask_document_question(
    document_id: UUID,
    payload: DocumentAskRequest,
    db: Session = Depends(get_db),
    embedding_service: EmbeddingBackend = Depends(get_embedding_service),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
    llm_service: LLMBackend = Depends(get_llm_service),
):
    """Answer a question strictly grounded in a single document."""
    return await execute_rag_ask(
        question=payload.question,
        session_id=payload.session_id,
        document_id=document_id,
        page_number=payload.page_number,
        top_k=payload.top_k,
        db=db,
        embedding_service=embedding_service,
        vector_store=vector_store,
        llm_service=llm_service,
    )


@router.post("/{document_id}/ask/stream")
async def ask_document_question_stream(
    document_id: UUID,
    request: Request,
    payload: DocumentAskRequest,
    db: Session = Depends(get_db),
    embedding_service: EmbeddingBackend = Depends(get_embedding_service),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
    llm_service: LLMBackend = Depends(get_llm_service),
):
    """Stream a grounded RAG answer scoped to a single document as NDJSON."""
    return await stream_rag_ask(
        request=request,
        question=payload.question,
        session_id=payload.session_id,
        document_id=document_id,
        page_number=payload.page_number,
        top_k=payload.top_k,
        db=db,
        embedding_service=embedding_service,
        vector_store=vector_store,
        llm_service=llm_service,
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    document_id: UUID,
    db: Session = Depends(get_db),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
):
    """
    Delete ChromaDB vectors first (fail-safe), then delete the document from
    PostgreSQL. If vector deletion fails, return 503 and preserve DB records.
    """

    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    try:
        vector_store.delete_document_vectors(document_id)
    except VectorStoreError:
        logger.exception(
            "Vector cleanup failed for document %s; preserving PostgreSQL record.",
            document_id,
        )
        raise HTTPException(
            status_code=503,
            detail="Vector store cleanup failed; document was not deleted.",
        )

    db.delete(document)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
