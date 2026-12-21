
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.chat import router as chat_router
from backend.app.api.documents import router as documents_router
from backend.app.api.summaries import router as summaries_router
from backend.app.core.config import get_settings
from backend.app.core.logging_config import setup_logging
from backend.app.database.session import check_db_connection, dispose_engine

settings = get_settings()
setup_logging(settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Starting %s v%s (%s)", settings.app_name, settings.app_version, settings.environment)
    yield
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
