from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from app.config import settings
from app.infra.logger import logger


class Base(DeclarativeBase):
    pass


def _build_sqlite_engine() -> Engine:
    path = Path(settings.db.sqlite_fallback)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.warning(f"Using SQLite fallback database: {path}")
    return create_engine(
        f"sqlite:///{path.as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )


@lru_cache(maxsize=1)
def _get_engine() -> Engine:
    url = settings.db.database_url
    safe_url = url.split("@")[-1] if "@" in url else url
    logger.info(f"Creating DB engine: {safe_url}")
    try:
        engine = create_engine(url, pool_pre_ping=True, future=True)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return engine
    except Exception as e:
        logger.warning(f"Primary database unavailable ({type(e).__name__}), falling back to SQLite")
        return _build_sqlite_engine()


def ensure_tables() -> None:
    """Create tables if missing（SQLite fallback 场景无需 alembic）。"""
    import app.system.models  # noqa: F401  确保模型已注册到 Base.metadata

    Base.metadata.create_all(bind=_get_engine())


def get_session_factory() -> sessionmaker[Session]:
    return sessionmaker(bind=_get_engine(), autoflush=False, autocommit=False, future=True)


def get_db():
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
