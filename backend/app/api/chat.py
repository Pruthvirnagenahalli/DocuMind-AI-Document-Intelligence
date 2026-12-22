from datetime import datetime, timedelta, timezone
from functools import partial
import logging
from uuid import UUID

import anyio
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select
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
from backend.app.models import ChatMessage, ChatSession, Document
from backend.app.schemas.chat import (
    AskRequest,
    AskResponse,
    ChatMessageCreate,
    ChatMessageResponse,
    ChatSessionCreate,
    ChatSessionResponse,
    CitationItem,
)
from backend.app.services.embedding_service import (
    EmbeddingBackend,
    EmbeddingError,
    get_embedding_service,
)
from backend.app.services.llm_service import (
    LLMBackend,
    LLMError,
    LLMModelNotFoundError,
    LLMTimeoutError,
    LLMUnavailableError,
    get_llm_service,
)
from backend.app.services.rag_service import (
    INSUFFICIENT_CONTEXT_ANSWER,
    RetrievedContext,
    generate_grounded_answer,
    hydrate_context_from_db,
    search_vector_hits,
    stream_grounded_answer,
)
from backend.app.services.vector_store import (
    ChromaVectorStore,
    VectorStoreError,
    get_vector_store,
)

logger = logging.getLogger(__name__)

router = APIRouter()


def _load_recent_history(
    db: Session,
    session_id: UUID,
    limit: int,
) -> list[dict[str, str]]:
    if limit <= 0:
        return []

    recent = list(
        db.scalars(
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc())
            .limit(limit)
        ).all()
    )
    recent.reverse()
    return [{"role": msg.role, "content": msg.content} for msg in recent]


async def _prepare_rag_context(
    *,
    question: str,
    session_id: UUID | None,
    document_id: UUID | None,
    page_number: int | None,
    top_k: int | None,
    db: Session,
    embedding_service: EmbeddingBackend,
    vector_store: ChromaVectorStore,
) -> tuple[str, ChatSession | None, UUID | None, list[dict[str, str]], RetrievedContext]:
    """Validate inputs, load history, retrieve hits, and hydrate PostgreSQL sources."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    settings = get_settings()
    resolved_top_k = top_k or settings.rag_top_k

    if document_id is not None and db.get(Document, document_id) is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    chat_session: ChatSession | None = None
    history_messages: list[dict[str, str]] = []
    if session_id is not None:
        chat_session = db.get(ChatSession, session_id)
        if chat_session is None:
            raise HTTPException(status_code=404, detail="Chat session not found.")
        if document_id is None and chat_session.document_id is not None:
            document_id = chat_session.document_id
        history_messages = _load_recent_history(
            db,
            chat_session.id,
            settings.rag_max_history_messages,
        )

    try:
        hits = await anyio.to_thread.run_sync(
            partial(
                search_vector_hits,
                cleaned_question,
                embedding_service,
                vector_store,
                top_k=resolved_top_k,
                document_id=document_id,
                page_number=page_number,
            )
        )
    except (EmbeddingError, VectorStoreError) as error:
        logger.exception("RAG retrieval failed.")
        raise HTTPException(status_code=503, detail=str(error))

    retrieved = hydrate_context_from_db(
        db,
        hits,
        max_context_chars=settings.rag_max_context_chars,
        min_score=settings.rag_min_score,
    )
    return cleaned_question, chat_session, document_id, history_messages, retrieved


def _persist_rag_exchange(
    *,
    db: Session,
    chat_session: ChatSession | None,
    document_id: UUID | None,
    cleaned_question: str,
    answer: str,
    citations_data: list[dict],
    used_llm: bool,
    insufficient_context: bool,
    model_name: str | None,
) -> AskResponse:
    """Persist session (if new) plus monotonically ordered user/assistant messages."""
    now = datetime.now(timezone.utc)
    if chat_session is None:
        chat_session = ChatSession(
            document_id=document_id,
            title=cleaned_question[:80],
            created_at=now,
            updated_at=now,
        )
        db.add(chat_session)
        db.flush()
    else:
        last_created = db.scalar(
            select(func.max(ChatMessage.created_at)).where(
                ChatMessage.session_id == chat_session.id
            )
        )
        if last_created is not None:
            if last_created.tzinfo is None:
                last_created = last_created.replace(tzinfo=timezone.utc)
            if now <= last_created:
                now = last_created + timedelta(microseconds=1)
        chat_session.updated_at = now

    user_message = ChatMessage(
        session_id=chat_session.id,
        role="user",
        content=cleaned_question,
        created_at=now,
    )
    assistant_message = ChatMessage(
        session_id=chat_session.id,
        role="assistant",
        content=answer,
        citations=citations_data,
        created_at=now + timedelta(microseconds=1),
    )
    db.add_all([user_message, assistant_message])
    db.commit()
    db.refresh(chat_session)
    db.refresh(user_message)
    db.refresh(assistant_message)

    return AskResponse(
        session_id=chat_session.id,
        user_message_id=user_message.id,
        assistant_message_id=assistant_message.id,
        question=cleaned_question,
        answer=answer,
        citations=[CitationItem.model_validate(item) for item in citations_data],
        used_llm=used_llm,
        insufficient_context=insufficient_context,
        model_name=model_name,
    )


async def execute_rag_ask(
    *,
    question: str,
    session_id: UUID | None,
    document_id: UUID | None,
    page_number: int | None,
    top_k: int | None,
    db: Session,
    embedding_service: EmbeddingBackend,
    vector_store: ChromaVectorStore,
    llm_service: LLMBackend,
) -> AskResponse:
    """
    Shared non-streaming RAG helper for `/api/chat/ask` and
    `/api/documents/{document_id}/ask`.
    """
    settings = get_settings()
    (
        cleaned_question,
        chat_session,
        resolved_document_id,
        history_messages,
        retrieved,
    ) = await _prepare_rag_context(
        question=question,
        session_id=session_id,
        document_id=document_id,
        page_number=page_number,
        top_k=top_k,
        db=db,
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    if not retrieved.citations:
        answer = INSUFFICIENT_CONTEXT_ANSWER
        citations_data: list[dict] = []
        used_llm = False
        insufficient_context = True
        model_name: str | None = None
    else:
        try:
            answer = await anyio.to_thread.run_sync(
                partial(
                    generate_grounded_answer,
                    cleaned_question,
                    retrieved.context_text,
                    history_messages,
                    llm_service,
                    num_predict=settings.ollama_rag_num_predict,
                )
            )
        except LLMTimeoutError as error:
            logger.warning("LLM generation timed out: %s", error)
            raise HTTPException(status_code=504, detail=str(error))
        except (LLMUnavailableError, LLMModelNotFoundError, LLMError) as error:
            logger.warning("LLM generation failed: %s", error)
            raise HTTPException(status_code=503, detail=str(error))

        citations_data = retrieved.citations
        used_llm = True
        insufficient_context = False
        model_name = llm_service.model_name

    return _persist_rag_exchange(
        db=db,
        chat_session=chat_session,
        document_id=resolved_document_id,
        cleaned_question=cleaned_question,
        answer=answer,
        citations_data=citations_data,
        used_llm=used_llm,
        insufficient_context=insufficient_context,
        model_name=model_name,
    )


async def stream_rag_ask(
    *,
    request: Request,
    question: str,
    session_id: UUID | None,
    document_id: UUID | None,
    page_number: int | None,
    top_k: int | None,
    db: Session,
    embedding_service: EmbeddingBackend,
    vector_store: ChromaVectorStore,
    llm_service: LLMBackend,
) -> StreamingResponse:
    """Shared NDJSON streaming RAG helper for `/ask/stream` endpoints."""
    settings = get_settings()
    (
        cleaned_question,
        chat_session,
        resolved_document_id,
        history_messages,
        retrieved,
    ) = await _prepare_rag_context(
        question=question,
        session_id=session_id,
        document_id=document_id,
        page_number=page_number,
        top_k=top_k,
        db=db,
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    async def event_stream():
        # Insufficient-context short-circuit: never call Ollama.
        if not retrieved.citations:
            yield format_ndjson(
                {
                    "type": "meta",
                    "citations": [],
                    "used_llm": False,
                    "insufficient_context": True,
                    "model_name": None,
                }
            )
            yield format_ndjson(
                {"type": "token", "content": INSUFFICIENT_CONTEXT_ANSWER}
            )
            saved = _persist_rag_exchange(
                db=db,
                chat_session=chat_session,
                document_id=resolved_document_id,
                cleaned_question=cleaned_question,
                answer=INSUFFICIENT_CONTEXT_ANSWER,
                citations_data=[],
                used_llm=False,
                insufficient_context=True,
                model_name=None,
            )
            yield format_ndjson(
                {"type": "done", **saved.model_dump(mode="json")}
            )
            return

        yield format_ndjson(
            {
                "type": "meta",
                "citations": retrieved.citations,
                "used_llm": True,
                "insufficient_context": False,
                "model_name": llm_service.model_name,
            }
        )

        stream_iter = stream_grounded_answer(
            cleaned_question,
            retrieved.context_text,
            history_messages,
            llm_service,
            num_predict=settings.ollama_rag_num_predict,
        )
        parts: list[str] = []
        completed = False

        try:
            while True:
                if await request.is_disconnected():
                    logger.info("Client disconnected during RAG stream; aborting.")
                    return

                chunk = await anyio.to_thread.run_sync(next_stream_chunk, stream_iter)
                if chunk is STREAM_END:
                    completed = True
                    break

                assert isinstance(chunk, str)
                parts.append(chunk)
                yield format_ndjson({"type": "token", "content": chunk})
        except LLMError as error:
            logger.warning("RAG streaming error: %s", error)
            yield format_ndjson(
                {
                    "type": "error",
                    "code": llm_error_code(error),
                    "detail": str(error),
                }
            )
            return
        except anyio.get_cancelled_exc_class():
            logger.info("RAG stream cancelled by client.")
            raise
        except Exception:
            logger.exception("Unexpected error during RAG streaming.")
            yield format_ndjson(
                {
                    "type": "error",
                    "code": "llm_error",
                    "detail": "An unexpected error occurred while generating the answer.",
                }
            )
            return
        finally:
            await anyio.to_thread.run_sync(close_stream_iterator, stream_iter)

        if not completed:
            return

        full_answer = "".join(parts).strip()
        if not full_answer:
            yield format_ndjson(
                {
                    "type": "error",
                    "code": "llm_error",
                    "detail": "Ollama returned an empty response.",
                }
            )
            return

        saved = _persist_rag_exchange(
            db=db,
            chat_session=chat_session,
            document_id=resolved_document_id,
            cleaned_question=cleaned_question,
            answer=full_answer,
            citations_data=retrieved.citations,
            used_llm=True,
            insufficient_context=False,
            model_name=llm_service.model_name,
        )
        yield format_ndjson({"type": "done", **saved.model_dump(mode="json")})

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/ask", response_model=AskResponse)
async def ask_question(
    payload: AskRequest,
    db: Session = Depends(get_db),
    embedding_service: EmbeddingBackend = Depends(get_embedding_service),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
    llm_service: LLMBackend = Depends(get_llm_service),
):
    """Answer a question strictly grounded in indexed documents with citations."""
    return await execute_rag_ask(
        question=payload.question,
        session_id=payload.session_id,
        document_id=payload.document_id,
        page_number=payload.page_number,
        top_k=payload.top_k,
        db=db,
        embedding_service=embedding_service,
        vector_store=vector_store,
        llm_service=llm_service,
    )


@router.post("/ask/stream")
async def ask_question_stream(
    request: Request,
    payload: AskRequest,
    db: Session = Depends(get_db),
    embedding_service: EmbeddingBackend = Depends(get_embedding_service),
    vector_store: ChromaVectorStore = Depends(get_vector_store),
    llm_service: LLMBackend = Depends(get_llm_service),
):
    """Stream a grounded RAG answer as NDJSON events."""
    return await stream_rag_ask(
        request=request,
        question=payload.question,
        session_id=payload.session_id,
        document_id=payload.document_id,
        page_number=payload.page_number,
        top_k=payload.top_k,
        db=db,
        embedding_service=embedding_service,
        vector_store=vector_store,
        llm_service=llm_service,
    )


@router.post(
    "/sessions",
    response_model=ChatSessionResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_chat_session(
    payload: ChatSessionCreate,
    db: Session = Depends(get_db),
):
    """Create a chat session optionally scoped to a document."""

    if payload.document_id is not None and db.get(Document, payload.document_id) is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    session = ChatSession(
        document_id=payload.document_id,
        title=payload.title,
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


@router.get("/sessions", response_model=list[ChatSessionResponse])
def list_chat_sessions(
    document_id: UUID | None = Query(default=None),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    """List persisted chat sessions ordered by most recently updated."""

    stmt = select(ChatSession)
    if document_id is not None:
        stmt = stmt.where(ChatSession.document_id == document_id)
    stmt = (
        stmt.order_by(ChatSession.updated_at.desc(), ChatSession.id.desc())
        .offset(skip)
        .limit(limit)
    )
    return db.scalars(stmt).all()


@router.get("/sessions/{session_id}", response_model=ChatSessionResponse)
def get_chat_session(
    session_id: UUID,
    db: Session = Depends(get_db),
):
    """Retrieve a single chat session."""

    chat_session = db.get(ChatSession, session_id)
    if chat_session is None:
        raise HTTPException(status_code=404, detail="Chat session not found.")

    return chat_session


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_chat_session(
    session_id: UUID,
    db: Session = Depends(get_db),
):
    """Delete a chat session and cascade-delete all its messages."""

    chat_session = db.get(ChatSession, session_id)
    if chat_session is None:
        raise HTTPException(status_code=404, detail="Chat session not found.")

    db.delete(chat_session)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/sessions/{session_id}/messages", response_model=list[ChatMessageResponse])
def list_chat_messages(
    session_id: UUID,
    db: Session = Depends(get_db),
):
    """List persisted messages for a chat session in chronological order."""

    if db.get(ChatSession, session_id) is None:
        raise HTTPException(status_code=404, detail="Chat session not found.")

    return db.scalars(
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
    ).all()


@router.post(
    "/sessions/{session_id}/messages",
    response_model=ChatMessageResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_chat_message(
    session_id: UUID,
    payload: ChatMessageCreate,
    db: Session = Depends(get_db),
):
    """Persist a chat message inside a session (LLM responses added in Phase 4)."""

    chat_session = db.get(ChatSession, session_id)
    if chat_session is None:
        raise HTTPException(status_code=404, detail="Chat session not found.")

    message = ChatMessage(
        session_id=session_id,
        role=payload.role,
        content=payload.content,
        citations=payload.citations,
    )
    chat_session.updated_at = datetime.now(timezone.utc)
    db.add(message)
    db.commit()
    db.refresh(message)
    return message
