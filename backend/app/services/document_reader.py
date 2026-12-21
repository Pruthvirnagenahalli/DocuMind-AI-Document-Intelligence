
from pathlib import Path

from charset_normalizer import from_bytes
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
import pymupdf


def extract_text_from_txt(file_path: str) -> str:
    """Extract text from a TXT file with UTF-8 and encoding fallback."""

    raw_bytes = Path(file_path).read_bytes()

    try:
        return raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        detected = from_bytes(raw_bytes).best()
        if detected is not None:
            return str(detected)
        return raw_bytes.decode("latin-1")


def extract_text_from_pdf(file_path: str) -> str:
    """Extract text from a PDF file, skipping blank pages."""

    text_pages = []

    with pymupdf.open(file_path) as pdf:
        if pdf.needs_pass:
            raise ValueError("Password-protected PDF files are not supported.")

        for page_number, page in enumerate(pdf, start=1):
            page_text = page.get_text().strip()

            if page_text:
                text_pages.append(
                    f"--- Page {page_number} ---\n{page_text}"
                )

    return "\n\n".join(text_pages)


def _extract_table_lines(table: Table) -> list[str]:
    """Extract non-empty table rows as pipe-delimited lines."""

    rows = []

    for row in table.rows:
        seen_cells = set()
        cells = []

        for cell in row.cells:
            cell_id = id(cell._tc)
            if cell_id in seen_cells:
                continue
            seen_cells.add(cell_id)
            cell_text = " ".join(cell.text.split())
            if cell_text:
                cells.append(cell_text)

        if cells:
            rows.append(" | ".join(cells))

    return rows


def extract_text_from_docx(file_path: str) -> str:
    """Extract paragraphs and tables from a DOCX file in document order."""

    document = Document(file_path)

    blocks = []

    for item in document.iter_inner_content():
        if isinstance(item, Paragraph):
            text = item.text.strip()
            if text:
                blocks.append(text)
        elif isinstance(item, Table):
            blocks.extend(_extract_table_lines(item))

    return "\n".join(blocks)


def extract_text(file_path: str) -> str:
    """Identify the file type and extract its text."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")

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
