from types import SimpleNamespace

import numpy as np
import pytest

from backend.app.services.embedding_service import (
    EmbeddingError,
    OnnxEmbeddingService,
)


class _FakeEncoding:
    def __init__(self, text: str) -> None:
        self.text = text
        self.ids = [101, 200, 102]
        self.attention_mask = [1, 1, 1]
        self.type_ids = [0, 0, 0]


class _FakeTokenizer:
    def __init__(self) -> None:
        self.seen_batches: list[list[str]] = []

    def enable_truncation(self, max_length: int) -> None:
        self.max_length = max_length

    def enable_padding(self, pad_id: int, pad_token: str) -> None:
        self.pad_id = pad_id

    def encode_batch(self, texts: list[str]) -> list[_FakeEncoding]:
        self.seen_batches.append(list(texts))
        return [_FakeEncoding(t) for t in texts]


class _FakeSession:
    def __init__(self, dim: int = 384, finite: bool = True) -> None:
        self.dim = dim
        self.finite = finite
        self.calls = 0

    def get_inputs(self):
        return [
            SimpleNamespace(name="input_ids"),
            SimpleNamespace(name="attention_mask"),
            SimpleNamespace(name="token_type_ids"),
        ]

    def get_outputs(self):
        return [SimpleNamespace(name="last_hidden_state")]

    def run(self, _output_names, feeds):
        self.calls += 1
        batch = feeds["input_ids"].shape[0]
        seq_len = feeds["input_ids"].shape[1]
        out = np.ones((batch, seq_len, self.dim), dtype=np.float32)
        # Make CLS token (index 0) distinct from token index 1 to verify CLS pooling.
        out[:, 0, :] = 3.0
        out[:, 1:, :] = 999.0
        if not self.finite:
            out[0, 0, 0] = np.nan
        return [out]


def _make_service(dim: int = 384, finite: bool = True):
    service = OnnxEmbeddingService(
        model_name="BAAI/bge-small-en-v1.5",
        batch_size=2,
        dimension=384,
        query_prefix="Represent this sentence for searching relevant passages: ",
    )
    tokenizer = _FakeTokenizer()
    session = _FakeSession(dim=dim, finite=finite)
    service._tokenizer = tokenizer
    service._session = session
    service._input_names = {"input_ids", "attention_mask", "token_type_ids"}
    service._output_name = "last_hidden_state"
    return service, tokenizer, session


def test_embed_documents_cls_pooling_normalization_and_batching():
    service, tokenizer, session = _make_service()
    vectors = service.embed_documents(["doc one", "doc two", "doc three"])

    assert len(vectors) == 3
    assert session.calls == 2  # batch_size=2 -> 2 batches
    # No query instruction prefix on documents.
    assert tokenizer.seen_batches == [["doc one", "doc two"], ["doc three"]]

    for vec in vectors:
        assert len(vec) == 384
        assert np.all(np.isfinite(vec))
        assert abs(np.linalg.norm(vec) - 1.0) < 1e-5
        # All components equal because CLS vector was constant 3.0 (not 999.0).
        expected = 1.0 / np.sqrt(384)
        assert abs(vec[0] - expected) < 1e-5


def test_embed_query_applies_official_bge_prefix():
    service, tokenizer, _ = _make_service()
    vec = service.embed_query("  What is DocuMind?  ")

    assert len(vec) == 384
    assert tokenizer.seen_batches == [
        ["Represent this sentence for searching relevant passages: What is DocuMind?"]
    ]
    assert abs(np.linalg.norm(vec) - 1.0) < 1e-5


def test_embed_empty_and_invalid_inputs():
    service, _, session = _make_service()
    assert service.embed_documents([]) == []
    assert session.calls == 0

    with pytest.raises(ValueError):
        service.embed_documents(["valid", "   "])
    with pytest.raises(ValueError):
        service.embed_query("   ")


def test_embed_rejects_wrong_dimension_and_non_finite_values():
    wrong_dim_service, _, _ = _make_service(dim=128)
    with pytest.raises(EmbeddingError, match="dimension"):
        wrong_dim_service.embed_documents(["hello"])

    nan_service, _, _ = _make_service(finite=False)
    with pytest.raises(EmbeddingError, match="non-finite"):
        nan_service.embed_documents(["hello"])


def test_lazy_loading_reuses_single_session(tmp_path, monkeypatch):
    load_calls = {"download": 0, "session": 0}
    fake_tokenizer = _FakeTokenizer()
    fake_session = _FakeSession()

    def _fake_download(repo_id, filename, cache_dir):
        load_calls["download"] += 1
        target = tmp_path / filename.replace("/", "_")
        target.write_bytes(b"stub")
        return str(target)

    monkeypatch.setattr(
        "backend.app.services.embedding_service.hf_hub_download",
        _fake_download,
    )
    monkeypatch.setattr(
        "backend.app.services.embedding_service.Tokenizer.from_file",
        lambda _path: fake_tokenizer,
    )
    monkeypatch.setattr(
        "backend.app.services.embedding_service.ort.InferenceSession",
        lambda *_args, **_kwargs: (load_calls.__setitem__("session", load_calls["session"] + 1) or fake_session),
    )

    service = OnnxEmbeddingService(cache_dir=str(tmp_path / "cache"))
    assert not service.is_loaded
    assert load_calls == {"download": 0, "session": 0}

    service.embed_documents(["first"])
    service.embed_query("second")
    assert service.is_loaded
    assert load_calls == {"download": 2, "session": 1}
