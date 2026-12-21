from uuid import uuid4

import pytest

from backend.app.services.vector_store import ChromaVectorStore


def test_persistent_vector_store_index_search_filter_and_delete(tmp_path):
    persist_dir = tmp_path / "chroma_test"
    store = ChromaVectorStore(
        persist_dir=str(persist_dir),
        collection_name="test_persist",
        embedding_model="fake/bge-small-en-v1.5",
    )

    doc_a = uuid4()
    doc_b = uuid4()
    chunk_a1 = uuid4()
    chunk_a2 = uuid4()
    chunk_b1 = uuid4()

    store.index_document_chunks(
        document_id=doc_a,
        filename="alpha.pdf",
        file_type=".pdf",
        chunks=[
            {"id": chunk_a1, "chunk_index": 0, "page_number": 1, "chunk_text": "Alpha page 1"},
            {"id": chunk_a2, "chunk_index": 1, "page_number": 2, "chunk_text": "Alpha page 2"},
        ],
        embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    store.index_document_chunks(
        document_id=doc_b,
        filename="beta.txt",
        file_type=".txt",
        chunks=[
            {"id": chunk_b1, "chunk_index": 0, "page_number": 1, "chunk_text": "Beta doc"},
        ],
        embeddings=[[0.0, 0.0, 1.0]],
    )
    assert store.get_collection_count() == 3

    # Verify cosine ranking
    hits = store.similarity_search([0.99, 0.1, 0.0], top_k=2)
    assert len(hits) == 2
    assert hits[0].chunk_id == chunk_a1
    assert hits[0].document_id == doc_a
    assert hits[0].score > hits[1].score

    # Verify document + page filters
    filtered = store.similarity_search(
        [1.0, 0.0, 0.0],
        top_k=5,
        document_id=doc_a,
        page_number=2,
    )
    assert len(filtered) == 1
    assert filtered[0].chunk_id == chunk_a2
    assert filtered[0].page_number == 2

    # Re-indexing same document must NOT create duplicates
    store.index_document_chunks(
        document_id=doc_a,
        filename="alpha.pdf",
        file_type=".pdf",
        chunks=[
            {"id": uuid4(), "chunk_index": 0, "page_number": 1, "chunk_text": "Alpha updated"},
        ],
        embeddings=[[0.8, 0.2, 0.0]],
    )
    assert store.get_collection_count() == 2

    # Delete removes only targeted document vectors
    store.delete_document_vectors(doc_a)
    assert store.get_collection_count() == 1

    ok, detail, count = store.check_health()
    assert (ok, detail, count) == (True, "connected", 1)

    # Release client handle before tmp_path cleanup on Windows
    store._client = None
    store._collection = None


def test_index_mismatched_lengths_raises(vector_store):
    with pytest.raises(ValueError, match="must match"):
        vector_store.index_document_chunks(
            document_id=uuid4(),
            filename="mismatch.txt",
            file_type=".txt",
            chunks=[{"id": uuid4(), "chunk_index": 0, "page_number": 1, "chunk_text": "x"}],
            embeddings=[],
        )


def test_similarity_search_validates_top_k(vector_store):
    with pytest.raises(ValueError, match="top_k"):
        vector_store.similarity_search([1.0, 0.0], top_k=0)
