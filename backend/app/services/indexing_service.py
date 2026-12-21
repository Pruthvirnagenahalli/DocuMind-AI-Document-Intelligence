import logging

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.models import Document, DocumentChunk
from backend.app.services.embedding_service import EmbeddingBackend, EmbeddingError
from backend.app.services.vector_store import ChromaVectorStore, VectorStoreError

logger = logging.getLogger(__name__)


class IndexingError(RuntimeError):
    """Raised when embedding generation or vector indexing fails."""


def index_document_chunks(
    db: Session,
    document: Document,
    chunks: list[DocumentChunk],
    embedding_service: EmbeddingBackend,
    vector_store: ChromaVectorStore,
) -> int:
    """
    Embed and index a document's chunks into ChromaDB using PostgreSQL UUIDs.

    Updates `document.status` to `"indexed"` on success, or `"indexing_failed"`
    on failure while preserving the PostgreSQL document and chunk records.
    """
    if not chunks:
        document.status = "indexed"
        db.commit()
        db.refresh(document)
        return 0

    try:
        texts = [chunk.chunk_text for chunk in chunks]
        embeddings = embedding_service.embed_documents(texts)
        payload = [
            {
                "id": chunk.id,
                "chunk_index": chunk.chunk_index,
                "page_number": chunk.page_number,
                "chunk_text": chunk.chunk_text,
            }
            for chunk in chunks
        ]
        indexed_count = vector_store.index_document_chunks(
            document_id=document.id,
            filename=document.filename,
            file_type=document.file_type,
            chunks=payload,
            embeddings=embeddings,
        )
        document.status = "indexed"
        db.commit()
        db.refresh(document)
        return indexed_count
    except (EmbeddingError, VectorStoreError, ValueError, Exception) as error:
        db.rollback()
        logger.exception("Indexing failed for document %s", document.id)
        try:
            document.status = "indexing_failed"
            db.add(document)
            db.commit()
            db.refresh(document)
        except Exception:
            db.rollback()
            logger.exception(
                "Could not update document %s status to indexing_failed",
                document.id,
            )
        raise IndexingError(
            f"Failed to index document {document.id}: {error}"
        ) from error


def reindex_document(
    db: Session,
    document: Document,
    embedding_service: EmbeddingBackend,
    vector_store: ChromaVectorStore,
) -> int:
    """Load persisted chunks from PostgreSQL and re-index them cleanly."""
    chunks = list(
        db.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document.id)
            .order_by(DocumentChunk.chunk_index.asc())
        ).all()
    )
    return index_document_chunks(
        db=db,
        document=document,
        chunks=chunks,
        embedding_service=embedding_service,
        vector_store=vector_store,
    )
