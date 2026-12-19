
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.app.services.document_reader import extract_text


router = APIRouter()

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a document and extract its text."""

    extension = Path(file.filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only PDF, DOCX and TXT files are supported."
        )

    content = await file.read(MAX_FILE_SIZE + 1)

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size must not exceed 10 MB."
        )

    if not content:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    temporary_path = None

    try:
        with NamedTemporaryFile(
            suffix=extension,
            delete=False
        ) as temporary_file:
            temporary_file.write(content)
            temporary_path = Path(temporary_file.name)

        extracted_text = extract_text(str(temporary_path))

        if not extracted_text.strip():
            raise HTTPException(
                status_code=422,
                detail="No readable text was found."
            )

        return {
            "filename": file.filename,
            "file_type": extension,
            "extracted_text": extracted_text,
            "message": "Document processed successfully."
        }

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=422,
            detail="Unable to process this document."
        )

    finally:
        await file.close()

        if temporary_path and temporary_path.exists():
            temporary_path.unlink()
