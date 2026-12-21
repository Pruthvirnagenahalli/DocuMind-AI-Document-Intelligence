from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.database.session import get_db
from backend.app.models import Document, Summary
from backend.app.schemas.summary import SummaryCreate, SummaryResponse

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
