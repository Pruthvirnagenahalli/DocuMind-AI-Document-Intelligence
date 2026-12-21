
from pathlib import Path

import pymupdf

from backend.app.services.document_reader import (
    extract_text_from_docx,
    extract_text_from_txt,
)
from backend.app.services.text_chunker import split_text_into_chunks


def extract_pdf_pages(file_path: str) -> list[dict]:
    """
    Extract text from a PDF page by page, skipping blank pages.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")

    pages = []

    with pymupdf.open(file_path) as pdf:
        if pdf.needs_pass:
            raise ValueError("Password-protected PDF files are not supported.")

        for page_number, page in enumerate(pdf, start=1):
            page_text = page.get_text().strip()

            if page_text:
                pages.append({
                    "page_number": page_number,
                    "text": page_text,
                })

    return pages


def extract_document_pages(file_path: str) -> list[dict]:
    """
    Extract structured page records for PDF, DOCX, and TXT files.

    PDFs preserve true page numbers. DOCX and TXT are returned as a single
    logical page (page_number=1) when non-empty.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")

    extension = path.suffix.lower()

    if extension == ".pdf":
        return extract_pdf_pages(file_path)

    if extension == ".txt":
        text = extract_text_from_txt(file_path).strip()
    elif extension == ".docx":
        text = extract_text_from_docx(file_path).strip()
    else:
        raise ValueError(f"Unsupported file format: {extension}")

    if not text:
        return []

    return [{"page_number": 1, "text": text}]


def create_document_chunks(
    pages: list[dict],
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[dict]:
    """
    Split extracted document pages into overlapping text chunks.
    Reuses split_text_into_chunks and preserves the original page number.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    all_chunks = []

    for page in pages:
        chunks = split_text_into_chunks(
            page["text"],
            chunk_size=chunk_size,
            overlap=overlap,
        )

        for chunk_text in chunks:
            all_chunks.append({
                "page_number": page["page_number"],
                "chunk_text": chunk_text,
            })

    return all_chunks
