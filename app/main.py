"""FastAPI application factory, lifecycle management, and middleware wiring."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.v1.endpoints.health import router as health_router
from app.api.v1.router import api_v1_router
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging, get_logger
from app.domain.interfaces.repositories import FileStorage
from app.domain.interfaces.retriever import LexicalIndex, Reranker
from app.domain.interfaces.vector_store import VectorStore
from app.infrastructure.embeddings.factory import (
    EmbeddingProviderFactory,
    build_default_embedding_factory,
)
from app.infrastructure.llm_providers.factory import (
    LLMProviderFactory,
    build_default_llm_factory,
)
from app.infrastructure.parsers.registry import ParserRegistry, build_default_parser_registry
from app.infrastructure.persistence.database import DatabaseManager
from app.infrastructure.persistence.file_storage import LocalFileStorage
from app.infrastructure.vector_stores.chroma_store import ChromaVectorStore
from app.services.chunking.factory import ChunkerFactory

logger = get_logger(__name__)


def create_app(
    *,
    settings: Settings | None = None,
    db_manager: DatabaseManager | None = None,
    vector_store: VectorStore | None = None,
    file_storage: FileStorage | None = None,
    parser_registry: ParserRegistry | None = None,
    chunker_factory: ChunkerFactory | None = None,
    embedding_factory: EmbeddingProviderFactory | None = None,
    llm_factory: LLMProviderFactory | None = None,
    reranker: Reranker | None = None,
    lexical_index: LexicalIndex | None = None,
) -> FastAPI:
    """Create and configure a FastAPI instance with injected infrastructure."""
    resolved_settings = settings or get_settings()
    configure_logging(
        log_level=resolved_settings.log_level,
        log_format=resolved_settings.log_format,
    )

    resolved_db = db_manager or DatabaseManager(
        resolved_settings.database_url,
        echo=resolved_settings.app_debug,
    )
    resolved_storage = file_storage or LocalFileStorage(resolved_settings.upload_dir)
    resolved_parsers = parser_registry or build_default_parser_registry()
    resolved_chunkers = chunker_factory or ChunkerFactory()
    resolved_embedders = embedding_factory or build_default_embedding_factory(resolved_settings)
    resolved_llms = llm_factory or build_default_llm_factory(resolved_settings)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.settings = resolved_settings
        application.state.db_manager = resolved_db
        application.state.file_storage = resolved_storage
        application.state.parser_registry = resolved_parsers
        application.state.chunker_factory = resolved_chunkers
        application.state.embedding_factory = resolved_embedders
        application.state.llm_factory = resolved_llms
        application.state.reranker = reranker
        application.state.lexical_index = lexical_index
        application.state.vector_store = vector_store or ChromaVectorStore(
            mode=resolved_settings.chroma_mode,
            host=resolved_settings.chroma_host,
            port=resolved_settings.chroma_port,
            ssl=resolved_settings.chroma_ssl,
            persist_dir=resolved_settings.chroma_persist_dir,
        )

        await resolved_db.init_models()
        logger.info(
            "application_started",
            app=resolved_settings.app_name,
            version=resolved_settings.app_version,
            env=resolved_settings.app_env,
            chroma_mode=resolved_settings.chroma_mode,
        )
        try:
            yield
        finally:
            await resolved_db.dispose()
            logger.info("application_stopped")

    application = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description="Modular, model-agnostic Universal RAG Platform.",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_allow_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def request_context_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = request.headers.get("X-Request-ID") or uuid4().hex
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "http_request",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=duration_ms,
            request_id=request_id,
        )
        return response

    register_exception_handlers(application)
    application.include_router(health_router)
    application.include_router(api_v1_router)

    frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
    if frontend_dir.is_dir():
        application.mount(
            "/static",
            StaticFiles(directory=str(frontend_dir)),
            name="frontend-static",
        )

        @application.get("/", include_in_schema=False)
        async def serve_frontend() -> FileResponse:
            return FileResponse(frontend_dir / "index.html")

    return application


app = create_app()
