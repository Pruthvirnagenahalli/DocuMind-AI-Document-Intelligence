import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from backend.app.models import ChatMessage, ChatSession, Document, DocumentChunk, Summary


def _create_sample_document(db_session, filename: str = "sample.txt") -> Document:
    doc = Document(
        filename=filename,
        file_type=".txt",
        file_size_bytes=120,
        content_sha256="a" * 64,
        extracted_text="Full extracted text",
        page_count=1,
        chunk_count=2,
    )
    db_session.add(doc)
    db_session.commit()
    db_session.refresh(doc)
    return doc


def test_document_and_chunk_relationships_and_defaults(db_session):
    doc = _create_sample_document(db_session)
    assert doc.id is not None
    assert doc.status == "processed"
    assert doc.created_at is not None
    assert doc.updated_at is not None

    c1 = DocumentChunk(
        document_id=doc.id,
        chunk_index=1,
        page_number=1,
        chunk_text="Second chunk",
        word_count=2,
    )
    c0 = DocumentChunk(
        document_id=doc.id,
        chunk_index=0,
        page_number=1,
        chunk_text="First chunk",
        word_count=2,
    )
    db_session.add_all([c1, c0])
    db_session.commit()

    db_session.expire_all()
    loaded = db_session.get(Document, doc.id)
    assert [c.chunk_index for c in loaded.chunks] == [0, 1]
    assert loaded.chunks[0].chunk_text == "First chunk"


def test_document_chunk_unique_constraint(db_session):
    doc = _create_sample_document(db_session)
    db_session.add(
        DocumentChunk(
            document_id=doc.id,
            chunk_index=0,
            page_number=1,
            chunk_text="Chunk A",
            word_count=2,
        )
    )
    db_session.commit()

    db_session.add(
        DocumentChunk(
            document_id=doc.id,
            chunk_index=0,
            page_number=1,
            chunk_text="Duplicate index",
            word_count=2,
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_summary_and_chat_relationships_and_citations(db_session):
    doc = _create_sample_document(db_session)

    summary = Summary(
        document_id=doc.id,
        summary_type="brief",
        content="Concise summary text.",
        model_name="llama3.2",
    )
    session = ChatSession(document_id=doc.id, title="Q&A Session")
    global_session = ChatSession(document_id=None, title="General Chat")
    db_session.add_all([summary, session, global_session])
    db_session.flush()

    m1 = ChatMessage(
        session_id=session.id,
        role="user",
        content="What is this document about?",
    )
    m2 = ChatMessage(
        session_id=session.id,
        role="assistant",
        content="It is a sample document.",
        citations=[{"page_number": 1, "chunk_index": 0}],
    )
    db_session.add_all([m1, m2])
    db_session.commit()

    db_session.expire_all()
    loaded_doc = db_session.get(Document, doc.id)
    assert len(loaded_doc.summaries) == 1
    assert loaded_doc.summaries[0].model_name == "llama3.2"
    assert len(loaded_doc.chat_sessions) == 1
    assert loaded_doc.chat_sessions[0].messages[1].citations == [
        {"page_number": 1, "chunk_index": 0}
    ]
    assert db_session.get(ChatSession, global_session.id) is not None


def test_chat_message_role_check_constraint(db_session):
    session = ChatSession(title="Role check test")
    db_session.add(session)
    db_session.commit()

    db_session.add(
        ChatMessage(
            session_id=session.id,
            role="invalid_role",
            content="Should fail",
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_cascade_delete_document_and_session(db_session):
    doc = _create_sample_document(db_session)
    chunk = DocumentChunk(
        document_id=doc.id,
        chunk_index=0,
        page_number=1,
        chunk_text="Chunk text",
        word_count=2,
    )
    summary = Summary(document_id=doc.id, summary_type="brief", content="Summary")
    session = ChatSession(document_id=doc.id, title="Linked session")
    db_session.add_all([chunk, summary, session])
    db_session.flush()
    msg = ChatMessage(session_id=session.id, role="user", content="Hello")
    db_session.add(msg)
    db_session.commit()

    # Delete document and verify all dependent rows cascade-delete
    db_session.delete(doc)
    db_session.commit()

    assert db_session.scalars(select(Document)).all() == []
    assert db_session.scalars(select(DocumentChunk)).all() == []
    assert db_session.scalars(select(Summary)).all() == []
    assert db_session.scalars(select(ChatSession)).all() == []
    assert db_session.scalars(select(ChatMessage)).all() == []
