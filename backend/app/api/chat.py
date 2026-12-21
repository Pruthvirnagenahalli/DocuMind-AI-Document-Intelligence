from datetime import datetime, timezone
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.database.session import get_db
from backend.app.models import ChatMessage, ChatSession, Document
from backend.app.schemas.chat import (
    ChatMessageCreate,
    ChatMessageResponse,
    ChatSessionCreate,
    ChatSessionResponse,
)

router = APIRouter()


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
