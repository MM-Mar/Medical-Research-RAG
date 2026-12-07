from __future__ import annotations
from functools import lru_cache
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from app.config import settings
from app.infra.logger import logger


class Base(DeclarativeBase):
    pass


@lru_cache(maxsize=1)
def _get_engine():
    url = settings.db.database_url
    safe_url = url.split('@')[-1] if '@' in url else url
    logger.info(f'Creating DB engine: {safe_url}')
    return create_engine(url, pool_pre_ping=True, future=True)


def get_session_factory() -> sessionmaker[Session]:
    return sessionmaker(bind=_get_engine(), autoflush=False, autocommit=False, future=True)


def get_db():
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
