from collections.abc import Generator
import logging

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import get_settings

logger = logging.getLogger(__name__)

_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def get_engine() -> Engine:
    """Return a lazily initialized, reusable SQLAlchemy Engine."""
    global _engine

    if _engine is None:
        database_url = get_settings().database_url
        if not database_url:
            raise RuntimeError(
                "DATABASE_URL is not configured. Set it in your .env file."
            )
        _engine = create_engine(
            database_url,
            pool_pre_ping=True,
        )

    return _engine


def get_session_factory() -> sessionmaker[Session]:
    """Return a reusable sessionmaker bound to the application engine."""
    global _session_factory

    if _session_factory is None:
        _session_factory = sessionmaker(
            bind=get_engine(),
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )

    return _session_factory


def dispose_engine() -> None:
    """Dispose the active SQLAlchemy engine and reset cached references."""
    global _engine, _session_factory

    if _engine is not None:
        _engine.dispose()
        _engine = None
    _session_factory = None


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a transactional database session."""
    session = get_session_factory()()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def check_db_connection(db: Session | None = None) -> tuple[bool, str]:
    """Verify PostgreSQL connectivity using a lightweight SELECT 1 probe."""
    try:
        if db is not None:
            db.execute(text("SELECT 1"))
        else:
            with get_engine().connect() as connection:
                connection.execute(text("SELECT 1"))
        return True, "connected"
    except Exception as error:
        # Log only the error class/message without exposing connection URLs.
        logger.warning("Database connectivity check failed: %s", type(error).__name__)
        return False, type(error).__name__
