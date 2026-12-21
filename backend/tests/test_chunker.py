import pytest

from backend.app.services.text_chunker import split_text_into_chunks


def test_empty_document_returns_no_chunks():
    assert split_text_into_chunks("") == []
    assert split_text_into_chunks("   \n\t  ") == []


def test_short_document_returns_single_chunk():
    chunks = split_text_into_chunks(
        "Python is easy to learn",
        chunk_size=10,
        overlap=2,
    )
    assert chunks == ["Python is easy to learn"]


def test_no_duplicate_trailing_chunk_when_shorter_than_chunk_size():
    words = " ".join(f"w{i}" for i in range(45))
    chunks = split_text_into_chunks(words, chunk_size=50, overlap=10)
    assert len(chunks) == 1
    assert chunks[0] == words


def test_exact_chunk_size_returns_single_chunk():
    words = " ".join(f"w{i}" for i in range(50))
    chunks = split_text_into_chunks(words, chunk_size=50, overlap=10)
    assert len(chunks) == 1
    assert chunks[0] == words


def test_multiple_chunks_preserve_overlap():
    words = [f"w{i}" for i in range(60)]
    chunks = split_text_into_chunks(" ".join(words), chunk_size=50, overlap=10)
    assert len(chunks) == 2
    assert chunks[0] == " ".join(words[0:50])
    assert chunks[1] == " ".join(words[40:60])


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [
        (0, 0),
        (-5, 0),
        (5, -1),
        (5, 5),
        (5, 10),
    ],
)
def test_invalid_chunk_configuration_raises(chunk_size, overlap):
    with pytest.raises(ValueError):
        split_text_into_chunks("Python programming", chunk_size=chunk_size, overlap=overlap)
