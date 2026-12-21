from pathlib import Path

from docx import Document
import pytest
from reportlab.pdfgen import canvas

from backend.app.services.document_reader import extract_text

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_extract_text_from_existing_sample_files():
    txt_text = extract_text(str(REPO_ROOT / "sample.txt"))
    assert "DocuMind is an AI-powered Document Intelligence System." in txt_text

    pdf_text = extract_text(str(REPO_ROOT / "sample.pdf"))
    assert "--- Page 1 ---" in pdf_text
    assert "DocuMind PDF Extraction Test" in pdf_text

    docx_text = extract_text(str(REPO_ROOT / "sample.docx"))
    assert "DocuMind DOCX Extraction Test" in docx_text


def test_extract_text_from_generated_tmp_files(tmp_path):
    txt_path = tmp_path / "sample.txt"
    txt_path.write_text("Temporary TXT content", encoding="utf-8")
    assert extract_text(str(txt_path)) == "Temporary TXT content"

    pdf_path = tmp_path / "sample.pdf"
    pdf = canvas.Canvas(str(pdf_path))
    pdf.drawString(100, 750, "Temp PDF Extraction Test")
    pdf.save()
    pdf_text = extract_text(str(pdf_path))
    assert "Temp PDF Extraction Test" in pdf_text

    docx_path = tmp_path / "sample.docx"
    document = Document()
    document.add_paragraph("Temp DOCX paragraph")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Header A"
    table.cell(0, 1).text = "Header B"
    table.cell(1, 0).text = "Value 1"
    table.cell(1, 1).text = "Value 2"
    document.save(str(docx_path))

    docx_text = extract_text(str(docx_path))
    assert "Temp DOCX paragraph" in docx_text
    assert "Header A | Header B" in docx_text
    assert "Value 1 | Value 2" in docx_text


def test_extract_text_blank_pdf_returns_empty_string(tmp_path):
    pdf_path = tmp_path / "blank.pdf"
    pdf = canvas.Canvas(str(pdf_path))
    pdf.showPage()
    pdf.save()

    assert extract_text(str(pdf_path)) == ""


def test_extract_text_txt_non_utf8_fallback(tmp_path):
    txt_path = tmp_path / "win1252.txt"
    txt_path.write_bytes("Caf\xe9 report \x96 Q4".encode("latin-1"))

    extracted = extract_text(str(txt_path))
    assert "Caf" in extracted
    assert "Q4" in extracted


def test_extract_text_missing_directory_and_unsupported(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_text(str(tmp_path / "does_not_exist.txt"))

    with pytest.raises(ValueError, match="not a file"):
        extract_text(str(tmp_path))

    bad_file = tmp_path / "archive.zip"
    bad_file.write_bytes(b"PK\x03\x04")
    with pytest.raises(ValueError, match="Unsupported file format"):
        extract_text(str(bad_file))
