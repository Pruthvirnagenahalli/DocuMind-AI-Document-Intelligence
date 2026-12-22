from functools import partial
import logging
from uuid import UUID

import anyio
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.api.streaming import (
    STREAM_END,
    close_stream_iterator,
    format_ndjson,
    llm_error_code,
    next_stream_chunk,
)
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
from backend.app.services.rag_service import (
    generate_document_summary,
    stream_document_summary,
)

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


@router.post("/{document_id}/summarize/stream")
async def summarize_document_stream(
    document_id: UUID,
    request: Request,
    payload: SummarizeRequest = SummarizeRequest(),
    db: Session = Depends(get_db),
    llm_service: LLMBackend = Depends(get_llm_service),
):
    """Stream a document summary as NDJSON events and persist only on completion."""

    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    settings = get_settings()
    extracted_text = document.extracted_text
    filename = document.filename

    async def event_stream():
        yield format_ndjson(
            {
                "type": "meta",
                "document_id": str(document_id),
                "summary_type": payload.summary_type,
                "model_name": llm_service.model_name,
            }
        )

        stream_iter = stream_document_summary(
            extracted_text,
            filename,
            payload.summary_type,
            llm_service,
            max_context_chars=settings.summary_max_context_chars,
            num_predict=settings.ollama_summary_num_predict,
        )
        parts: list[str] = []
        completed = False

        try:
            while True:
                if await request.is_disconnected():
                    logger.info(
                        "Client disconnected during summary stream for %s; aborting.",
                        document_id,
                    )
                    return

                chunk = await anyio.to_thread.run_sync(next_stream_chunk, stream_iter)
                if chunk is STREAM_END:
                    completed = True
                    break

                assert isinstance(chunk, str)
                parts.append(chunk)
                yield format_ndjson({"type": "token", "content": chunk})
        except LLMError as error:
            logger.warning("Summary streaming failed for %s: %s", document_id, error)
            yield format_ndjson(
                {
                    "type": "error",
                    "code": llm_error_code(error),
                    "detail": str(error),
                }
            )
            return
        except anyio.get_cancelled_exc_class():
            logger.info("Summary stream cancelled for %s.", document_id)
            raise
        except Exception:
            logger.exception("Unexpected error during summary streaming for %s.", document_id)
            yield format_ndjson(
                {
                    "type": "error",
                    "code": "llm_error",
                    "detail": "An unexpected error occurred while generating the summary.",
                }
            )
            return
        finally:
            await anyio.to_thread.run_sync(close_stream_iterator, stream_iter)

        if not completed:
            return

        full_summary = "".join(parts).strip()
        if not full_summary:
            yield format_ndjson(
                {
                    "type": "error",
                    "code": "llm_error",
                    "detail": "Ollama returned an empty summary.",
                }
            )
            return

        summary = Summary(
            document_id=document_id,
            summary_type=payload.summary_type,
            content=full_summary,
            model_name=llm_service.model_name,
        )
        db.add(summary)
        db.commit()
        db.refresh(summary)

        yield format_ndjson(
            {
                "type": "done",
                "summary": SummaryResponse.model_validate(summary).model_dump(mode="json"),
            }
        )

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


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
