import logging
import os
from pathlib import Path
import threading
from typing import Protocol

from huggingface_hub import hf_hub_download
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from backend.app.core.config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    """Raised when local embedding model loading or inference fails."""


class EmbeddingBackend(Protocol):
    """Backend-agnostic embedding interface (ONNX today, FastEmbed-compatible)."""

    @property
    def model_name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Apply L2 normalization matching sentence-transformers Normalize module."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return vectors / norms


class OnnxEmbeddingService:
    """
    Local CPU embedding service backed directly by ONNX Runtime + tokenizers.

    Default configuration targets the verified official BAAI/bge-small-en-v1.5
    artifact (`onnx/model.onnx`):
      - 384-dimensional embeddings
      - CLS token pooling (`1_Pooling/config.json`: pooling_mode_cls_token=true)
      - L2 normalization (`modules.json`: 2_Normalize)
      - Official retrieval query prefix (`README.md`)
      - No instruction prefix on passages/documents
      - Max sequence length 512 (`sentence_bert_config.json`)
    """

    def __init__(
        self,
        model_name: str | None = None,
        onnx_file: str | None = None,
        tokenizer_file: str | None = None,
        cache_dir: str | None = None,
        max_length: int | None = None,
        batch_size: int | None = None,
        dimension: int | None = None,
        query_prefix: str | None = None,
    ) -> None:
        settings = get_settings()
        self._model_name = model_name or settings.embedding_model
        self._onnx_file = onnx_file or settings.embedding_onnx_file
        self._tokenizer_file = tokenizer_file or settings.embedding_tokenizer_file
        self._cache_dir = cache_dir or settings.model_cache_dir
        self._max_length = max_length or settings.embedding_max_length
        self._batch_size = batch_size or settings.embedding_batch_size
        self._dimension = dimension or settings.embedding_dimension
        self._query_prefix = (
            settings.embedding_query_prefix if query_prefix is None else query_prefix
        )

        self._lock = threading.Lock()
        self._session: ort.InferenceSession | None = None
        self._tokenizer: Tokenizer | None = None
        self._input_names: set[str] = set()
        self._output_name: str | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def is_loaded(self) -> bool:
        return self._session is not None and self._tokenizer is not None

    def _ensure_loaded(self) -> None:
        """Lazily download (if absent) and load the ONNX session and tokenizer."""
        if self._session is not None and self._tokenizer is not None:
            return

        with self._lock:
            if self._session is not None and self._tokenizer is not None:
                return

            try:
                cache_path = Path(self._cache_dir).resolve()
                cache_path.mkdir(parents=True, exist_ok=True)
                os.environ.setdefault("HF_HOME", str(cache_path))
                os.environ.setdefault("HF_HUB_CACHE", str(cache_path))
                os.environ.setdefault("HF_XET_CACHE", str(cache_path / "xet"))
                os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

                logger.info(
                    "Loading ONNX embedding model %s (%s) into %s",
                    self._model_name,
                    self._onnx_file,
                    cache_path,
                )

                model_path = hf_hub_download(
                    repo_id=self._model_name,
                    filename=self._onnx_file,
                    cache_dir=str(cache_path),
                )
                tokenizer_path = hf_hub_download(
                    repo_id=self._model_name,
                    filename=self._tokenizer_file,
                    cache_dir=str(cache_path),
                )

                tokenizer = Tokenizer.from_file(tokenizer_path)
                tokenizer.enable_truncation(max_length=self._max_length)
                tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

                session_options = ort.SessionOptions()
                session_options.graph_optimization_level = (
                    ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                )
                session = ort.InferenceSession(
                    model_path,
                    sess_options=session_options,
                    providers=["CPUExecutionProvider"],
                )

                self._tokenizer = tokenizer
                self._session = session
                self._input_names = {inp.name for inp in session.get_inputs()}
                self._output_name = session.get_outputs()[0].name
                logger.info(
                    "Loaded embedding model %s (inputs=%s, output=%s)",
                    self._model_name,
                    sorted(self._input_names),
                    self._output_name,
                )
            except Exception as error:
                logger.exception("Failed to load embedding model %s", self._model_name)
                raise EmbeddingError(
                    f"Unable to load embedding model '{self._model_name}': {error}"
                ) from error

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        """Tokenize, run ONNX inference, apply CLS pooling and L2 normalization."""
        self._ensure_loaded()
        assert self._tokenizer is not None
        assert self._session is not None
        assert self._output_name is not None

        encodings = self._tokenizer.encode_batch(texts)
        input_ids = np.array([enc.ids for enc in encodings], dtype=np.int64)
        attention_mask = np.array(
            [enc.attention_mask for enc in encodings], dtype=np.int64
        )

        feeds: dict[str, np.ndarray] = {}
        if "input_ids" in self._input_names:
            feeds["input_ids"] = input_ids
        if "attention_mask" in self._input_names:
            feeds["attention_mask"] = attention_mask
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.array(
                [enc.type_ids for enc in encodings], dtype=np.int64
            )

        raw_output = self._session.run([self._output_name], feeds)[0]

        if raw_output.ndim == 3:
            # CLS pooling matches 1_Pooling/config.json (pooling_mode_cls_token=true)
            pooled = raw_output[:, 0, :]
        elif raw_output.ndim == 2:
            pooled = raw_output
        else:
            raise EmbeddingError(
                f"Unexpected ONNX output shape: {tuple(raw_output.shape)}"
            )

        if pooled.shape[1] != self._dimension:
            raise EmbeddingError(
                f"Expected embedding dimension {self._dimension}, got {pooled.shape[1]}"
            )

        pooled = pooled.astype(np.float32, copy=False)
        if not np.all(np.isfinite(pooled)):
            raise EmbeddingError("Embedding model produced non-finite values.")

        return _l2_normalize(pooled)

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        results: list[np.ndarray] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            results.append(self._encode_batch(batch))

        all_vectors = np.vstack(results)
        return all_vectors.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized document/passage embeddings (no query prefix)."""
        if not texts:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("All document texts must be non-empty strings.")

        try:
            return self._embed_texts(texts)
        except (EmbeddingError, ValueError):
            raise
        except Exception as error:
            logger.exception("Document embedding inference failed.")
            raise EmbeddingError(f"Embedding inference failed: {error}") from error

    def embed_query(self, query: str) -> list[float]:
        """Generate a normalized retrieval query embedding with BGE prefix."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query text must be a non-empty string.")

        prefixed = f"{self._query_prefix}{query.strip()}"
        try:
            return self._embed_texts([prefixed])[0]
        except (EmbeddingError, ValueError):
            raise
        except Exception as error:
            logger.exception("Query embedding inference failed.")
            raise EmbeddingError(f"Query embedding inference failed: {error}") from error


_embedding_lock = threading.Lock()
_embedding_service: OnnxEmbeddingService | None = None


def get_embedding_service() -> EmbeddingBackend:
    """Return a lazily created singleton embedding service."""
    global _embedding_service
    if _embedding_service is None:
        with _embedding_lock:
            if _embedding_service is None:
                _embedding_service = OnnxEmbeddingService()
    return _embedding_service


def reset_embedding_service() -> None:
    """Clear the cached embedding service singleton (useful for tests/shutdown)."""
    global _embedding_service
    with _embedding_lock:
        _embedding_service = None
