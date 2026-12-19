
from fastapi import FastAPI

from backend.app.api.documents import router as documents_router

app = FastAPI(
    title="DocuMind API",
    description="AI-powered Document Intelligence System",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Welcome to DocuMind!",
        "status": "Backend is running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


app.include_router(
    documents_router,
    prefix="/api/documents",
    tags=["Documents"]
)
