from io import BytesIO

from docx import Document
from reportlab.pdfgen import canvas

from backend.app.core.config import get_settings
from backend.app.main import app


def _build_pdf_bytes(text: str | None) -> bytes:
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer)
    if text:
        pdf.drawString(72, 720, text)
    pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def _build_docx_bytes(paragraph: str) -> bytes:
    buffer = BytesIO()
    doc = Document()
    doc.add_paragraph(paragraph)
    doc.save(buffer)
    return buffer.getvalue()


def test_home_and_health_endpoints(client):
    home = client.get("/")
    assert home.status_code == 200
    assert home.json() == {
        "message": "Welcome to DocuMind!",
        "status": "Backend is running",
    }

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "healthy"}


def test_upload_txt_pdf_docx_success(client):
    txt_resp = client.post(
        "/api/documents/upload",
        files={"file": ("notes.txt", b"Hello DocuMind API test", "text/plain")},
    )
    assert txt_resp.status_code == 200
    txt_data = txt_resp.json()
    assert txt_data["id"]
    assert txt_data["filename"] == "notes.txt"
    assert txt_data["file_type"] == ".txt"
    assert txt_data["file_size_bytes"] == len(b"Hello DocuMind API test")
    assert txt_data["status"] == "processed"
    assert "Hello DocuMind API test" in txt_data["extracted_text"]
    assert txt_data["page_count"] == 1
    assert txt_data["chunk_count"] == 1

    pdf_resp = client.post(
        "/api/documents/upload",
        files={"file": ("report.pdf", _build_pdf_bytes("Quarterly PDF text"), "application/pdf")},
    )
    assert pdf_resp.status_code == 200
    pdf_data = pdf_resp.json()
    assert pdf_data["id"]
    assert pdf_data["file_type"] == ".pdf"
    assert "Quarterly PDF text" in pdf_data["extracted_text"]
    assert pdf_data["page_count"] == 1
    assert pdf_data["chunk_count"] == 1

    docx_resp = client.post(
        "/api/documents/upload",
        files={
            "file": (
                "memo.docx",
                _build_docx_bytes("Project DOCX content"),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert docx_resp.status_code == 200
    docx_data = docx_resp.json()
    assert docx_data["id"]
    assert docx_data["file_type"] == ".docx"
    assert "Project DOCX content" in docx_data["extracted_text"]
    assert docx_data["page_count"] == 1
    assert docx_data["chunk_count"] == 1


def test_upload_validation_errors(client):
    bad_ext = client.post(
        "/api/documents/upload",
        files={"file": ("script.exe", b"binary", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    empty_file = client.post(
        "/api/documents/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert empty_file.status_code == 400

    spoofed_pdf = client.post(
        "/api/documents/upload",
        files={"file": ("fake.pdf", b"not a real pdf", "application/pdf")},
    )
    assert spoofed_pdf.status_code == 400

    spoofed_docx = client.post(
        "/api/documents/upload",
        files={"file": ("fake.docx", b"not a zip archive", "application/octet-stream")},
    )
    assert spoofed_docx.status_code == 400

    binary_txt = client.post(
        "/api/documents/upload",
        files={"file": ("bad.txt", b"abc\x00def", "text/plain")},
    )
    assert binary_txt.status_code == 400


def test_upload_blank_pdf_returns_422(client):
    blank_resp = client.post(
        "/api/documents/upload",
        files={"file": ("blank.pdf", _build_pdf_bytes(None), "application/pdf")},
    )
    assert blank_resp.status_code == 422
    assert blank_resp.json()["detail"] == "No readable text was found."


def test_upload_oversized_file_returns_413(client):
    max_bytes = get_settings().max_file_size_bytes
    big_resp = client.post(
        "/api/documents/upload",
        files={"file": ("huge.txt", b"a" * (max_bytes + 1), "text/plain")},
    )
    assert big_resp.status_code == 413


def test_cors_header_allowed_origin(client):
    resp = client.options(
        "/api/documents/upload",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
