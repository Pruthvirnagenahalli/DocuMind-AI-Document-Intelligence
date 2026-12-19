
from pathlib import Path

import pymupdf


def extract_pdf_pages(file_path: str) -> list[dict]:
    """
    Extract text from a PDF page by page.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    pages = []

    with pymupdf.open(file_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):

            page_text = page.get_text().strip()

            if page_text:
                pages.append({
                    "page_number": page_number,
                    "text": page_text
                })

    return pages


def create_document_chunks(
    pages: list[dict],
    chunk_size: int = 500,
    overlap: int = 50
) -> list[dict]:
    """
    Split PDF pages into overlapping text chunks.
    Preserve the original page number.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    all_chunks = []

    for page in pages:
        words = page["text"].split()
        start = 0

        while start < len(words):
            end = start + chunk_size

            chunk_text = " ".join(words[start:end])

            all_chunks.append({
                "page_number": page["page_number"],
                "chunk_text": chunk_text
            })

            start += chunk_size - overlap

    return all_chunks
