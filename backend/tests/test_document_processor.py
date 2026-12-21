from pathlib import Path

from docx import Document
import pytest
from reportlab.pdfgen import canvas

from backend.app.services.document_processor import (
    create_document_chunks,
    extract_document_pages,
    extract_pdf_pages,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_extract_pdf_pages_reads_existing_sample():
    pages = extract_pdf_pages(str(REPO_ROOT / "sample.pdf"))
    assert len(pages) == 1
    assert pages[0]["page_number"] == 1
    assert "DocuMind PDF Extraction Test" in pages[0]["text"]


def test_extract_pdf_pages_skips_blank_pages_and_preserves_numbers(tmp_path):
    pdf_path = tmp_path / "multipage.pdf"
    pdf = canvas.Canvas(str(pdf_path))
    pdf.drawString(72, 720, "Page one content")
    pdf.showPage()
    # Blank page 2
    pdf.showPage()
    pdf.drawString(72, 720, "Page three content")
    pdf.save()

    pages = extract_pdf_pages(str(pdf_path))
    assert len(pages) == 2
    assert pages[0]["page_number"] == 1
    assert "Page one content" in pages[0]["text"]
    assert pages[1]["page_number"] == 3
    assert "Page three content" in pages[1]["text"]


def test_create_document_chunks_preserves_page_numbers():
    pages = [
        {"page_number": 1, "text": " ".join(f"a{i}" for i in range(60))},
        {"page_number": 3, "text": " ".join(f"b{i}" for i in range(45))},
    ]
    chunks = create_document_chunks(pages, chunk_size=50, overlap=10)
    assert [c["page_number"] for c in chunks] == [1, 1, 3]
    assert len(chunks[2]["chunk_text"].split()) == 45


def test_create_document_chunks_validates_params_even_when_empty():
    with pytest.raises(ValueError):
        create_document_chunks([], chunk_size=0, overlap=0)
    with pytest.raises(ValueError):
        create_document_chunks([], chunk_size=5, overlap=5)


def test_extract_document_pages_supports_txt_and_docx(tmp_path):
    txt_path = tmp_path / "note.txt"
    txt_path.write_text("Hello DocuMind TXT", encoding="utf-8")
    txt_pages = extract_document_pages(str(txt_path))
    assert txt_pages == [{"page_number": 1, "text": "Hello DocuMind TXT"}]

    docx_path = tmp_path / "note.docx"
    doc = Document()
    doc.add_paragraph("Hello DocuMind DOCX")
    doc.save(str(docx_path))
    docx_pages = extract_document_pages(str(docx_path))
    assert docx_pages == [{"page_number": 1, "text": "Hello DocuMind DOCX"}]


def test_extract_document_pages_missing_and_unsupported(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_document_pages(str(tmp_path / "missing.pdf"))

    bad_path = tmp_path / "data.csv"
    bad_path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file format"):
        extract_document_pages(str(bad_path))
