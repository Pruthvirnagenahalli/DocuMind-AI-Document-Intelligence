from functools import partial
import logging
from uuid import UUID

import anyio
from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import get_settings
from backend.app.database.session import get_db
from backend.app.models import Document, Summary
from backend.app.schemas.summary import SummarizeRequest, SummaryCreate, SummaryResponse
from backend.app.services.llm_service import (
    LLMBackend,
    LLMError,
    LLMModelNotFoundError,
    LLMTimeoutError,
    LLMUnavailableError,
    get_llm_service,
)
from backend.app.services.rag_service import generate_document_summary

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/{document_id}/summaries", response_model=list[SummaryResponse])
def list_document_summaries(
    document_id: UUID,
    db: Session = Depends(get_db),
):
    """List persisted summaries for a document."""

    if db.get(Document, document_id) is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    return db.scalars(
        select(Summary)
        .where(Summary.document_id == document_id)
        .order_by(Summary.created_at.desc(), Summary.id.desc())
    ).all()


@router.post(
    "/{document_id}/summaries",
    response_model=SummaryResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_document_summary(
    document_id: UUID,
    payload: SummaryCreate,
    db: Session = Depends(get_db),
):
    """Persist a summary record for a document (generation added in Phase 4)."""

    if db.get(Document, document_id) is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    summary = Summary(
        document_id=document_id,
        summary_type=payload.summary_type,
        content=payload.content,
        model_name=payload.model_name,
    )
    db.add(summary)
    db.commit()
    db.refresh(summary)
    return summary


@router.post(
    "/{document_id}/summarize",
    response_model=SummaryResponse,
    status_code=status.HTTP_201_CREATED,
)
async def summarize_document(
    document_id: UUID,
    payload: SummarizeRequest = SummarizeRequest(),
    db: Session = Depends(get_db),
    llm_service: LLMBackend = Depends(get_llm_service),
):
    """Generate and persist a document summary using Ollama."""

    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    settings = get_settings()

    try:
        summary_text = await anyio.to_thread.run_sync(
            partial(
                generate_document_summary,
                document.extracted_text,
                document.filename,
                payload.summary_type,
                llm_service,
                max_context_chars=settings.summary_max_context_chars,
                num_predict=settings.ollama_summary_num_predict,
            )
        )
    except LLMTimeoutError as error:
        logger.warning("Summarization timed out for document %s: %s", document_id, error)
        raise HTTPException(status_code=504, detail=str(error))
    except (LLMUnavailableError, LLMModelNotFoundError, LLMError) as error:
        logger.warning("Summarization failed for document %s: %s", document_id, error)
        raise HTTPException(status_code=503, detail=str(error))

    summary = Summary(
        document_id=document_id,
        summary_type=payload.summary_type,
        content=summary_text,
        model_name=llm_service.model_name,
    )
    db.add(summary)
    db.commit()
    db.refresh(summary)
    return summary


@router.delete(
    "/{document_id}/summaries/{summary_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_document_summary(
    document_id: UUID,
    summary_id: UUID,
    db: Session = Depends(get_db),
):
    """Delete a persisted summary belonging to a document."""

    summary = db.scalar(
        select(Summary).where(
            Summary.id == summary_id,
            Summary.document_id == document_id,
        )
    )
    if summary is None:
        raise HTTPException(status_code=404, detail="Summary not found.")

    db.delete(summary)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
