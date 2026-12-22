from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "DocuMind API"
    app_version: str = "1.0.0"
    environment: str = "development"
    debug: bool = True
    log_level: str = "INFO"

    # CORS
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ]
    )

    # Upload & chunking
    max_file_size_mb: int = Field(default=10, ge=1)
    allowed_extensions: list[str] = Field(
        default_factory=lambda: [".pdf", ".docx", ".txt"]
    )
    chunk_size: int = Field(default=500, gt=0)
    chunk_overlap: int = Field(default=50, ge=0)

    # Phase 2 placeholder (PostgreSQL — verified/wired in Phase 2)
    database_url: str | None = None

    # Phase 3 settings (Local ONNX embeddings + ChromaDB)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_onnx_file: str = "onnx/model.onnx"
    embedding_tokenizer_file: str = "tokenizer.json"
    embedding_max_length: int = Field(default=512, gt=0)
    embedding_batch_size: int = Field(default=32, gt=0)
    embedding_dimension: int = Field(default=384, gt=0)
    embedding_query_prefix: str = (
        "Represent this sentence for searching relevant passages: "
    )
    model_cache_dir: str = "data/models/hf_cache"
    chroma_persist_dir: str = "data/chroma_db"
    chroma_collection_name: str = "documind_chunks"
    default_search_top_k: int = Field(default=5, ge=1, le=50)

    # Phase 4 settings (Ollama local LLM + RAG)
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2:3b"
    ollama_timeout_seconds: float = Field(default=120.0, gt=0)
    ollama_health_timeout_seconds: float = Field(default=5.0, gt=0)
    ollama_num_ctx: int = Field(default=2048, ge=512)
    ollama_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    ollama_keep_alive: str = "15m"
    ollama_rag_num_predict: int = Field(default=256, gt=0)
    ollama_summary_num_predict: int = Field(default=384, gt=0)
    rag_top_k: int = Field(default=5, ge=1, le=20)
    rag_max_context_chars: int = Field(default=8000, ge=500)
    rag_max_history_messages: int = Field(default=6, ge=0, le=30)
    rag_min_score: float = Field(default=0.58, ge=-1.0, le=1.0)
    summary_max_context_chars: int = Field(default=6000, ge=500)

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def allowed_extensions_set(self) -> set[str]:
        return {ext.lower() for ext in self.allowed_extensions}


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
