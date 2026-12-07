from __future__ import annotations
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import router
from app.infra.logger import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info('Medical-Research-RAG API starting up')
    yield
    logger.info('Medical-Research-RAG API shutting down')


def create_app() -> FastAPI:
    app = FastAPI(
        title='Medical-Research-RAG',
        description='医学研究 RAG + 多 Agent 协作系统',
        version='0.1.0',
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=['*'],
        allow_credentials=True,
        allow_methods=['*'],
        allow_headers=['*'],
    )

    app.include_router(router)

    @app.get('/')
    async def root():
        return {
            'name': 'Medical-Research-RAG',
            'version': '0.1.0',
            'docs': '/docs',
            'health': '/api/v1/health',
        }

    return app


app = create_app()
