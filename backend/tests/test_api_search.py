from io import BytesIO
from uuid import UUID

from reportlab.pdfgen import canvas
from sqlalchemy import select

from backend.app.main import app
from backend.app.models import Document, DocumentChunk
from backend.app.services.embedding_service import EmbeddingError, get_embedding_service
from backend.app.services.vector_store import VectorStoreError, get_vector_store


def _build_pdf_bytes(pages: list[str]) -> bytes:
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer)
    for text in pages:
        pdf.drawString(72, 720, text)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def test_upload_auto_indexes_and_semantic_search(client, db_session, vector_store):
    pdf_bytes = _build_pdf_bytes(
        [
            "Quarterly financial revenue profit balance sheet report",
            "Machine learning neural network transformer embeddings search",
        ]
    )
    upload_resp = client.post(
        "/api/documents/upload",
        files={"file": ("mixed.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_resp.status_code == 200
    data = upload_resp.json()
    doc_id = data["id"]
    assert data["status"] == "indexed"
    assert vector_store.get_collection_count() == 2

    # Vector IDs must match PostgreSQL chunk UUIDs
    pg_chunks = db_session.scalars(
        select(DocumentChunk).order_by(DocumentChunk.chunk_index.asc())
    ).all()
    assert len(pg_chunks) == 2

    search_resp = client.post(
        "/api/search",
        json={"query": "neural network embeddings", "top_k": 2},
    )
    assert search_resp.status_code == 200
    sdata = search_resp.json()
    assert sdata["total_results"] == 2
    assert sdata["results"][0]["document_id"] == doc_id
    assert sdata["results"][0]["page_number"] == 2
    assert sdata["results"][0]["chunk_id"] == str(pg_chunks[1].id)
    assert sdata["results"][0]["score"] >= sdata["results"][1]["score"]

    # Page-scoped filter
    page1_resp = client.post(
        "/api/search",
        json={"query": "financial revenue", "document_id": doc_id, "page_number": 1},
    )
    assert page1_resp.status_code == 200
    assert page1_resp.json()["total_results"] == 1
    assert page1_resp.json()["results"][0]["page_number"] == 1


def test_upload_indexing_failure_returns_200_and_reindex_recovers(
    client, db_session, fake_embedding_service, vector_store
):
    class _FailingEmbedder:
        model_name = "fake/failing"
        dimension = 384

        def embed_documents(self, _texts):
            raise EmbeddingError("simulated ONNX failure")

        def embed_query(self, _query):
            raise EmbeddingError("simulated ONNX failure")

    app.dependency_overrides[get_embedding_service] = lambda: _FailingEmbedder()
    upload_resp = client.post(
        "/api/documents/upload",
        files={"file": ("recover.txt", b"Important preserved document text", "text/plain")},
    )
    assert upload_resp.status_code == 200
    data = upload_resp.json()
    doc_id = data["id"]
    assert data["status"] == "indexing_failed"
    assert vector_store.get_collection_count() == 0

    # PostgreSQL records preserved
    assert db_session.get(Document, UUID(doc_id)) is not None
    assert len(db_session.scalars(select(DocumentChunk)).all()) == 1

    # Restore working embedder and reindex cleanly
    app.dependency_overrides[get_embedding_service] = lambda: fake_embedding_service
    reindex_resp = client.post(f"/api/documents/{doc_id}/reindex")
    assert reindex_resp.status_code == 200
    assert reindex_resp.json()["status"] == "indexed"
    assert reindex_resp.json()["indexed_chunks"] == 1
    assert vector_store.get_collection_count() == 1

    # Reindex again must not create duplicates
    reindex_again = client.post(f"/api/documents/{doc_id}/reindex")
    assert reindex_again.status_code == 200
    assert vector_store.get_collection_count() == 1


def test_delete_document_fail_safe_on_vector_error(client, db_session, vector_store):
    upload_resp = client.post(
        "/api/documents/upload",
        files={"file": ("keepme.txt", b"Do not lose this record", "text/plain")},
    )
    doc_id = upload_resp.json()["id"]
    assert vector_store.get_collection_count() == 1

    class _FailingVectorStore:
        collection_name = "failing"

        def delete_document_vectors(self, _doc_id):
            raise VectorStoreError("chroma down")

        def check_health(self):
            return False, "VectorStoreError", 0

    app.dependency_overrides[get_vector_store] = lambda: _FailingVectorStore()
    del_fail = client.delete(f"/api/documents/{doc_id}")
    assert del_fail.status_code == 503

    # PostgreSQL document and chunk MUST remain intact
    assert client.get(f"/api/documents/{doc_id}").status_code == 200
    assert len(db_session.scalars(select(DocumentChunk)).all()) == 1

    # Restore vector store and delete succeeds cleanly
    app.dependency_overrides[get_vector_store] = lambda: vector_store
    del_ok = client.delete(f"/api/documents/{doc_id}")
    assert del_ok.status_code == 204
    assert vector_store.get_collection_count() == 0
    assert client.get(f"/api/documents/{doc_id}").status_code == 404


def test_search_empty_store_and_health_vector(client, vector_store):
    empty_resp = client.post("/api/search", json={"query": "anything"})
    assert empty_resp.status_code == 200
    assert empty_resp.json() == {"query": "anything", "results": [], "total_results": 0}

    ok_health = client.get("/health/vector")
    assert ok_health.status_code == 200
    assert ok_health.json()["vector_store"] == "connected"
    assert ok_health.json()["vector_count"] == 0

    class _DownVectorStore:
        collection_name = "down"

        def check_health(self):
            return False, "RuntimeError", 0

    app.dependency_overrides[get_vector_store] = lambda: _DownVectorStore()
    bad_health = client.get("/health/vector")
    assert bad_health.status_code == 503
    assert bad_health.json()["vector_store"] == "unreachable"
