from contextlib import asynccontextmanager
import logging

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.chat import router as chat_router
from backend.app.api.documents import router as documents_router
from backend.app.api.search import router as search_router
from backend.app.api.summaries import router as summaries_router
from backend.app.core.config import get_settings
from backend.app.core.logging_config import setup_logging
from backend.app.database.session import check_db_connection, dispose_engine
from backend.app.services.embedding_service import reset_embedding_service
from backend.app.services.llm_service import (
    LLMBackend,
    get_llm_service,
    reset_llm_service,
)
from backend.app.services.vector_store import (
    ChromaVectorStore,
    get_vector_store,
    reset_vector_store,
)

settings = get_settings()
setup_logging(settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info(
        "Starting %s v%s (%s)",
        settings.app_name,
        settings.app_version,
        settings.environment,
    )
    yield
    reset_llm_service()
    reset_embedding_service()
    reset_vector_store()
    dispose_engine()
    logger.info("Shutting down %s", settings.app_name)


app = FastAPI(
    title=settings.app_name,
    description="AI-powered Document Intelligence System",
    version=settings.app_version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "Welcome to DocuMind!",
        "status": "Backend is running",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
    }


@app.get("/health/db")
def database_health_check():
    ok, detail = check_db_connection()
    if ok:
        return {
            "status": "ok",
            "database": "connected",
        }
    return JSONResponse(
        status_code=503,
        content={
            "status": "error",
            "database": "unreachable",
            "detail": detail,
        },
    )


@app.get("/health/vector")
def vector_health_check(
    vector_store: ChromaVectorStore = Depends(get_vector_store),
):
    ok, detail, count = vector_store.check_health()
    if ok:
        return {
            "status": "ok",
            "vector_store": "connected",
            "collection": vector_store.collection_name,
            "vector_count": count,
        }
    return JSONResponse(
        status_code=503,
        content={
            "status": "error",
            "vector_store": "unreachable",
            "detail": detail,
        },
    )


@app.get("/health/llm")
def llm_health_check(
    llm_service: LLMBackend = Depends(get_llm_service),
):
    health = llm_service.check_health()
    body = {
        "status": "ok" if health.ok else "error",
        "ollama": health.status,
        "model": health.model,
        "model_available": health.model_available,
        "available_models": health.available_models,
        "detail": health.detail,
    }
    if health.ok:
        return body
    return JSONResponse(status_code=503, content=body)


app.include_router(
    documents_router,
    prefix="/api/documents",
    tags=["Documents"],
)

app.include_router(
    summaries_router,
    prefix="/api/documents",
    tags=["Summaries"],
)

app.include_router(
    chat_router,
    prefix="/api/chat",
    tags=["Chat"],
)

app.include_router(
    search_router,
    prefix="/api/search",
    tags=["Search"],
)
