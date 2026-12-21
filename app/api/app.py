from __future__ import annotations
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.mcp_routes import build_mcp_asgi_app, router as mcp_router
from app.api.v1.admin import router as admin_router
from app.api.v1.auth import router as auth_router
from app.api.v1.chat import router as chat_router
from app.api.v1.conversation import router as conversation_router
from app.api.v1.eval import router as eval_router
from app.api.v1.health import router as health_router
from app.api.v1.ingestion import router as ingestion_router
from app.api.v1.tools import router as tools_router
from app.infra.logger import logger

API_PREFIX = "/api/v1"


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Medical-Research-RAG API starting up")
    try:
        from app.core.trace import configure_tracing

        configure_tracing()
    except Exception as e:
        logger.warning(f"Tracing init skipped: {e}")
    try:
        from app.infra.db import ensure_tables

        ensure_tables()
        logger.info("Database tables ensured")
    except Exception as e:
        logger.warning(f"Database init skipped: {e}")
    yield
    logger.info("Medical-Research-RAG API shutting down")


def create_app(mount_mcp: bool = True) -> FastAPI:
    from app.config import settings
    from app.core.rate_limiter import TokenBucketRateLimiter

    app = FastAPI(
        title="Medical-Research-RAG",
        description="医学研究 RAG + 多 Agent 协作系统",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.rate_limiter = TokenBucketRateLimiter(
        capacity=settings.rate_limit.rate_limit_capacity,
        refill_rate=settings.rate_limit.rate_limit_refill_rate,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    for r in (
        health_router,
        chat_router,
        conversation_router,
        tools_router,
        auth_router,
        eval_router,
        ingestion_router,
        admin_router,
        mcp_router,
    ):
        app.include_router(r, prefix=API_PREFIX)

    if mount_mcp:
        try:
            app.mount("/mcp", build_mcp_asgi_app())
        except Exception as e:  # pragma: no cover
            logger.warning(f"MCP mount skipped: {e}")

    @app.get("/")
    async def root():
        return {
            "name": "Medical-Research-RAG",
            "version": "0.1.0",
            "docs": "/docs",
            "health": "/api/v1/health",
        }

    return app


app = create_app()
