from collections.abc import Generator
import math
import re
from uuid import uuid4

import chromadb
from chromadb.config import Settings as ChromaSettings
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.core.config import get_settings
from backend.app.database.base import Base
from backend.app.database.session import get_db
from backend.app.main import app
import backend.app.models  # noqa: F401  Register ORM models on Base.metadata
from backend.app.services.embedding_service import get_embedding_service
from backend.app.services.llm_service import LLMHealthStatus, get_llm_service
from backend.app.services.vector_store import ChromaVectorStore, get_vector_store


class FakeLLMService:
    """Deterministic local-only LLM stub for offline RAG tests."""

    def __init__(self, model_name: str = "llama3.2:3b") -> None:
        self._model_name = model_name
        self.calls: list[list[dict[str, str]]] = []
        self.next_response = "Grounded answer citing [Source 1]."

    @property
    def model_name(self) -> str:
        return self._model_name

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        num_ctx: int | None = None,
        num_predict: int | None = None,
    ) -> str:
        self.calls.append(list(messages))
        return self.next_response

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        num_ctx: int | None = None,
        num_predict: int | None = None,
    ):
        self.calls.append(list(messages))
        words = self.next_response.split(" ")
        for idx, word in enumerate(words):
            suffix = " " if idx < len(words) - 1 else ""
            yield word + suffix

    def check_health(self) -> LLMHealthStatus:
        return LLMHealthStatus(
            ok=True,
            status="connected",
            model=self._model_name,
            model_available=True,
            available_models=[self._model_name],
            detail="Fake LLM ready.",
        )


class FakeEmbeddingService:
    """Deterministic local-only 384-dim embedder for fast offline tests."""

    def __init__(self, dimension: int = 384) -> None:
        self._dimension = dimension
        self.model_name = "fake/bge-small-en-v1.5"

    @property
    def dimension(self) -> int:
        return self._dimension

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * self._dimension
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        for token in tokens:
            bucket = sum(ord(ch) * (idx + 1) for idx, ch in enumerate(token)) % self._dimension
            vec[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [self._encode(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


@pytest.fixture
def db_session() -> Generator[Session, None, None]:
    """Provide a fresh isolated in-memory SQLite session with FK enforcement."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fks(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(
        bind=engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


@pytest.fixture
def fake_embedding_service() -> FakeEmbeddingService:
    return FakeEmbeddingService(dimension=384)


@pytest.fixture
def vector_store(fake_embedding_service: FakeEmbeddingService) -> ChromaVectorStore:
    """Provide an isolated ephemeral ChromaDB collection per test."""
    ephemeral_client = chromadb.EphemeralClient(
        settings=ChromaSettings(anonymized_telemetry=False)
    )
    return ChromaVectorStore(
        collection_name=f"test_chunks_{uuid4().hex}",
        embedding_model=fake_embedding_service.model_name,
        client=ephemeral_client,
    )


@pytest.fixture
def fake_llm_service() -> FakeLLMService:
    return FakeLLMService(model_name="llama3.2:3b")


@pytest.fixture
def client(
    db_session: Session,
    fake_embedding_service: FakeEmbeddingService,
    vector_store: ChromaVectorStore,
    fake_llm_service: FakeLLMService,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient wired to isolated DB, embeddings, vector store, and LLM."""
    # FakeEmbeddingService uses simple token-hash vectors whose cosine scores are
    # lower than real BAAI/bge-small-en-v1.5 vectors; tests asserting threshold
    # calibration explicitly exercise the production default (0.58).
    monkeypatch.setenv("RAG_MIN_SCORE", "0.0")
    get_settings.cache_clear()

    def _override_get_db() -> Generator[Session, None, None]:
        try:
            yield db_session
        except Exception:
            db_session.rollback()
            raise

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_embedding_service] = lambda: fake_embedding_service
    app.dependency_overrides[get_vector_store] = lambda: vector_store
    app.dependency_overrides[get_llm_service] = lambda: fake_llm_service
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()
        get_settings.cache_clear()
