
from pathlib import Path

import pymupdf
from docx import Document


def extract_text_from_txt(file_path: str) -> str:
    """Extract text from a TXT file."""

    path = Path(file_path)

    return path.read_text(encoding="utf-8")


def extract_text_from_pdf(file_path: str) -> str:
    """Extract text from a PDF file."""

    text_pages = []

    with pymupdf.open(file_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            page_text = page.get_text()

            text_pages.append(
                f"--- Page {page_number} ---\n{page_text}"
            )

    return "\n\n".join(text_pages)


def extract_text_from_docx(file_path: str) -> str:
    """Extract text from a DOCX file."""

    document = Document(file_path)

    paragraphs = []

    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            paragraphs.append(paragraph.text)

    return "\n".join(paragraphs)


def extract_text(file_path: str) -> str:
    """Identify the file type and extract its text."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    extension = path.suffix.lower()

    if extension == ".txt":
        return extract_text_from_txt(file_path)

    elif extension == ".pdf":
        return extract_text_from_pdf(file_path)

    elif extension == ".docx":
        return extract_text_from_docx(file_path)

    else:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )
