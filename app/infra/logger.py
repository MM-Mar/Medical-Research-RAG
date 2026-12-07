from __future__ import annotations
import sys
from pathlib import Path
from loguru import logger
from app.config import settings

def setup_logger() -> None:
    logger.remove()
    fmt = (
        '<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | '
        '<level>{level: <8}</level> | '
        '<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - '
        '<level>{message}</level>'
    )
    logger.add(sys.stdout, level=settings.log.log_level, format=fmt, colorize=True)
    log_file = Path(settings.log.log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger.add(str(log_file), level='DEBUG', format=fmt, rotation='10 MB', retention='7 days', compression='zip', enqueue=True)

setup_logger()
__all__ = ['logger']
