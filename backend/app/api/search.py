import logging

import anyio
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.database.session import get_db
from backend.app.models import Document, DocumentChunk
from backend.app.schemas.search import SearchRequest, SearchResponse, SearchResultItem
from backend.app.services.embedding_service import (
    EmbeddingBackend,
    EmbeddingError,
    get_embedding_service,
)
from backend.app.services.vector_store import (
    ChromaVectorStore,
    VectorStoreError,
    get_vector_store,
)

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("", response_model=SearchResponse)
async def semantic_search(
    payload: SearchRequest,
    db: Session = Depends(get_db),
    embedding_service: EmbeddingBackend = Depends(get_embedding_service),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
):
    """Search indexed document chunks by semantic similarity."""

    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Search query must not be empty.")

    settings = get_settings()
    top_k = payload.top_k or settings.default_search_top_k

    try:
        query_embedding = await anyio.to_thread.run_sync(
            embedding_service.embed_query,
            query,
        )
        hits = await anyio.to_thread.run_sync(
            vector_store.similarity_search,
            query_embedding,
            top_k,
            payload.document_id,
            payload.page_number,
        )
    except (EmbeddingError, VectorStoreError) as error:
        logger.exception("Semantic search failed.")
        raise HTTPException(status_code=503, detail=str(error))

    if not hits:
        return SearchResponse(query=query, results=[], total_results=0)

    # Hydrate and verify results from PostgreSQL (source of truth).
    chunk_ids = [hit.chunk_id for hit in hits]
    rows = db.execute(
        select(DocumentChunk, Document)
        .join(Document, DocumentChunk.document_id == Document.id)
        .where(DocumentChunk.id.in_(chunk_ids))
    ).all()
    chunk_map = {chunk.id: (chunk, doc) for chunk, doc in rows}

    results: list[SearchResultItem] = []
    for hit in hits:
        match = chunk_map.get(hit.chunk_id)
        if match is None:
            logger.warning(
                "Skipping vector hit %s not found in PostgreSQL.",
                hit.chunk_id,
            )
            continue
        chunk, doc = match
        results.append(
            SearchResultItem(
                chunk_id=chunk.id,
                document_id=doc.id,
                filename=doc.filename,
                file_type=doc.file_type,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                chunk_text=chunk.chunk_text,
                score=round(hit.score, 6),
            )
        )

    return SearchResponse(
        query=query,
        results=results,
        total_results=len(results),
    )
