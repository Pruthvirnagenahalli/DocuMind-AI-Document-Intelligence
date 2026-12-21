from dataclasses import dataclass
import logging
from pathlib import Path
import threading
from typing import Any
from uuid import UUID

import chromadb
from chromadb.config import Settings as ChromaSettings

from backend.app.core.config import get_settings

logger = logging.getLogger(__name__)


class VectorStoreError(RuntimeError):
    """Raised when ChromaDB persistence, indexing, search, or deletion fails."""


@dataclass(frozen=True)
class VectorSearchHit:
    """Single semantic similarity hit returned from ChromaDB."""

    chunk_id: UUID
    document_id: UUID
    chunk_index: int
    page_number: int
    filename: str
    file_type: str
    chunk_text: str
    score: float
    distance: float


class ChromaVectorStore:
    """Persistent ChromaDB vector store keyed by PostgreSQL chunk UUIDs."""

    def __init__(
        self,
        persist_dir: str | None = None,
        collection_name: str | None = None,
        embedding_model: str | None = None,
        client: chromadb.ClientAPI | None = None,
    ) -> None:
        settings = get_settings()
        self._persist_dir = persist_dir or settings.chroma_persist_dir
        self._collection_name = collection_name or settings.chroma_collection_name
        self._embedding_model = embedding_model or settings.embedding_model
        self._lock = threading.Lock()
        self._client: chromadb.ClientAPI | None = client
        self._collection = None

    @property
    def collection_name(self) -> str:
        return self._collection_name

    def _get_collection(self):
        if self._collection is not None:
            return self._collection

        with self._lock:
            if self._collection is not None:
                return self._collection

            try:
                if self._client is None:
                    persist_path = Path(self._persist_dir).resolve()
                    persist_path.mkdir(parents=True, exist_ok=True)
                    self._client = chromadb.PersistentClient(
                        path=str(persist_path),
                        settings=ChromaSettings(anonymized_telemetry=False),
                    )

                collection = self._client.get_or_create_collection(
                    name=self._collection_name,
                    metadata={
                        "hnsw:space": "cosine",
                        "embedding_model": self._embedding_model,
                    },
                )

                stored_model = (collection.metadata or {}).get("embedding_model")
                if stored_model and stored_model != self._embedding_model:
                    logger.warning(
                        "ChromaDB collection '%s' was indexed with model '%s', "
                        "but current config specifies '%s'. Reindexing is recommended.",
                        self._collection_name,
                        stored_model,
                        self._embedding_model,
                    )

                self._collection = collection
                return collection
            except Exception as error:
                logger.exception("Failed to initialize ChromaDB collection '%s'", self._collection_name)
                raise VectorStoreError(
                    f"Unable to initialize vector store: {error}"
                ) from error

    def index_document_chunks(
        self,
        document_id: UUID,
        filename: str,
        file_type: str,
        chunks: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> int:
        """
        Replace all vectors for `document_id` atomically-by-document:
        deletes any prior vectors for this document, then upserts using
        deterministic PostgreSQL chunk UUIDs as vector IDs.
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")

        collection = self._get_collection()
        doc_id_str = str(document_id)

        try:
            # Remove prior vectors for this document to prevent stale/duplicate entries.
            collection.delete(where={"document_id": doc_id_str})

            if not chunks:
                return 0

            ids = [str(chunk["id"]) for chunk in chunks]
            documents = [chunk["chunk_text"] for chunk in chunks]
            metadatas = [
                {
                    "document_id": doc_id_str,
                    "chunk_id": str(chunk["id"]),
                    "chunk_index": int(chunk["chunk_index"]),
                    "page_number": int(chunk["page_number"]),
                    "filename": filename,
                    "file_type": file_type,
                }
                for chunk in chunks
            ]

            collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
            return len(ids)
        except Exception as error:
            logger.exception("Failed to index vectors for document %s", document_id)
            raise VectorStoreError(
                f"Failed to index vectors for document {document_id}: {error}"
            ) from error

    def delete_document_vectors(self, document_id: UUID) -> None:
        """Delete all vectors belonging to `document_id`."""
        collection = self._get_collection()
        try:
            collection.delete(where={"document_id": str(document_id)})
        except Exception as error:
            logger.exception("Failed to delete vectors for document %s", document_id)
            raise VectorStoreError(
                f"Failed to delete vectors for document {document_id}: {error}"
            ) from error

    def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        document_id: UUID | None = None,
        page_number: int | None = None,
    ) -> list[VectorSearchHit]:
        """Run cosine similarity search with optional document/page filters."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        collection = self._get_collection()

        try:
            total = collection.count()
            if total == 0:
                return []

            filters: list[dict[str, Any]] = []
            if document_id is not None:
                filters.append({"document_id": str(document_id)})
            if page_number is not None:
                filters.append({"page_number": int(page_number)})

            where: dict[str, Any] | None = None
            if len(filters) == 1:
                where = filters[0]
            elif len(filters) > 1:
                where = {"$and": filters}

            raw = collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, total),
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as error:
            logger.exception("ChromaDB similarity search failed.")
            raise VectorStoreError(f"Vector search failed: {error}") from error

        ids_batch = raw.get("ids") or [[]]
        docs_batch = raw.get("documents") or [[]]
        meta_batch = raw.get("metadatas") or [[]]
        dist_batch = raw.get("distances") or [[]]

        hits: list[VectorSearchHit] = []
        for idx, vector_id in enumerate(ids_batch[0]):
            metadata = meta_batch[0][idx] or {}
            distance = float(dist_batch[0][idx])
            hits.append(
                VectorSearchHit(
                    chunk_id=UUID(metadata.get("chunk_id", vector_id)),
                    document_id=UUID(metadata["document_id"]),
                    chunk_index=int(metadata["chunk_index"]),
                    page_number=int(metadata["page_number"]),
                    filename=str(metadata.get("filename", "")),
                    file_type=str(metadata.get("file_type", "")),
                    chunk_text=str(docs_batch[0][idx] or ""),
                    score=1.0 - distance,
                    distance=distance,
                )
            )

        return hits

    def get_collection_count(self) -> int:
        """Return total number of indexed chunk vectors."""
        return int(self._get_collection().count())

    def check_health(self) -> tuple[bool, str, int]:
        """Verify ChromaDB availability and return (ok, status_detail, count)."""
        try:
            count = self.get_collection_count()
            return True, "connected", count
        except Exception as error:
            logger.warning("Vector store health check failed: %s", type(error).__name__)
            return False, type(error).__name__, 0


_vector_store_lock = threading.Lock()
_vector_store: ChromaVectorStore | None = None


def get_vector_store() -> ChromaVectorStore:
    """Return a lazily created singleton ChromaVectorStore."""
    global _vector_store
    if _vector_store is None:
        with _vector_store_lock:
            if _vector_store is None:
                _vector_store = ChromaVectorStore()
    return _vector_store


def reset_vector_store() -> None:
    """Clear the cached vector store singleton (useful for tests/shutdown)."""
    global _vector_store
    with _vector_store_lock:
        _vector_store = None
