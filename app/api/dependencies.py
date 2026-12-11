"""FastAPI dependency injection providers."""

from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.domain.interfaces.repositories import FileStorage
from app.domain.interfaces.retriever import LexicalIndex, Reranker
from app.domain.interfaces.vector_store import VectorStore
from app.infrastructure.embeddings.factory import EmbeddingProviderFactory
from app.infrastructure.llm_providers.factory import LLMProviderFactory
from app.infrastructure.parsers.registry import ParserRegistry
from app.infrastructure.persistence.database import DatabaseManager
from app.infrastructure.persistence.repositories import (
    SQLAlchemyDocumentRepository,
    SQLAlchemyProjectRepository,
)
from app.services.chunking.factory import ChunkerFactory
from app.services.collection_service import CollectionService
from app.services.ingestion.ingestion_service import IngestionService
from app.services.project_service import ProjectService
from app.services.provider_service import ProviderService
from app.services.rag.rag_service import RAGEngine
from app.services.retrieval.hybrid import HybridRetriever
from app.services.retrieval.retrieval_service import RetrievalService


def get_app_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_db_manager(request: Request) -> DatabaseManager:
    db_manager: DatabaseManager = request.app.state.db_manager
    return db_manager


async def get_db_session(
    db_manager: DatabaseManager = Depends(get_db_manager),
) -> AsyncIterator[AsyncSession]:
    async for session in db_manager.session():
        yield session


def get_vector_store(request: Request) -> VectorStore:
    vector_store: VectorStore = request.app.state.vector_store
    return vector_store


def get_file_storage(request: Request) -> FileStorage:
    file_storage: FileStorage = request.app.state.file_storage
    return file_storage


def get_project_repository(
    session: AsyncSession = Depends(get_db_session),
) -> SQLAlchemyProjectRepository:
    return SQLAlchemyProjectRepository(session)


def get_document_repository(
    session: AsyncSession = Depends(get_db_session),
) -> SQLAlchemyDocumentRepository:
    return SQLAlchemyDocumentRepository(session)


def get_project_service(
    project_repo: SQLAlchemyProjectRepository = Depends(get_project_repository),
    vector_store: VectorStore = Depends(get_vector_store),
    file_storage: FileStorage = Depends(get_file_storage),
) -> ProjectService:
    return ProjectService(
        project_repo=project_repo,
        vector_store=vector_store,
        file_storage=file_storage,
    )


def get_collection_service(
    vector_store: VectorStore = Depends(get_vector_store),
) -> CollectionService:
    return CollectionService(vector_store=vector_store)


def get_parser_registry(request: Request) -> ParserRegistry:
    registry: ParserRegistry = request.app.state.parser_registry
    return registry


def get_chunker_factory(request: Request) -> ChunkerFactory:
    factory: ChunkerFactory = request.app.state.chunker_factory
    return factory


def get_embedding_factory(request: Request) -> EmbeddingProviderFactory:
    factory: EmbeddingProviderFactory = request.app.state.embedding_factory
    return factory


def get_ingestion_service(
    project_repo: SQLAlchemyProjectRepository = Depends(get_project_repository),
    document_repo: SQLAlchemyDocumentRepository = Depends(get_document_repository),
    vector_store: VectorStore = Depends(get_vector_store),
    file_storage: FileStorage = Depends(get_file_storage),
    parser_registry: ParserRegistry = Depends(get_parser_registry),
    chunker_factory: ChunkerFactory = Depends(get_chunker_factory),
    embedding_factory: EmbeddingProviderFactory = Depends(get_embedding_factory),
    settings: Settings = Depends(get_app_settings),
) -> IngestionService:
    return IngestionService(
        project_repo=project_repo,
        document_repo=document_repo,
        vector_store=vector_store,
        file_storage=file_storage,
        parser_registry=parser_registry,
        chunker_factory=chunker_factory,
        embedding_factory=embedding_factory,
        settings=settings,
    )


def get_reranker(request: Request) -> Reranker | None:
    reranker: Reranker | None = getattr(request.app.state, "reranker", None)
    return reranker


def get_lexical_index(request: Request) -> LexicalIndex | None:
    lexical_index: LexicalIndex | None = getattr(request.app.state, "lexical_index", None)
    return lexical_index


def get_retrieval_service(
    project_repo: SQLAlchemyProjectRepository = Depends(get_project_repository),
    vector_store: VectorStore = Depends(get_vector_store),
    embedding_factory: EmbeddingProviderFactory = Depends(get_embedding_factory),
    reranker: Reranker | None = Depends(get_reranker),
) -> RetrievalService:
    return RetrievalService(
        project_repo=project_repo,
        vector_store=vector_store,
        embedding_factory=embedding_factory,
        reranker=reranker,
    )


def get_hybrid_retriever(
    project_repo: SQLAlchemyProjectRepository = Depends(get_project_repository),
    vector_retriever: RetrievalService = Depends(get_retrieval_service),
    lexical_index: LexicalIndex | None = Depends(get_lexical_index),
    reranker: Reranker | None = Depends(get_reranker),
) -> HybridRetriever:
    return HybridRetriever(
        project_repo=project_repo,
        vector_retriever=vector_retriever,
        lexical_index=lexical_index,
        reranker=reranker,
    )


def get_llm_factory(request: Request) -> LLMProviderFactory:
    factory: LLMProviderFactory = request.app.state.llm_factory
    return factory


def get_provider_service(
    llm_factory: LLMProviderFactory = Depends(get_llm_factory),
    embedding_factory: EmbeddingProviderFactory = Depends(get_embedding_factory),
    settings: Settings = Depends(get_app_settings),
) -> ProviderService:
    return ProviderService(
        llm_factory=llm_factory,
        embedding_factory=embedding_factory,
        settings=settings,
    )


def get_rag_engine(
    retrieval_service: RetrievalService = Depends(get_retrieval_service),
    llm_factory: LLMProviderFactory = Depends(get_llm_factory),
) -> RAGEngine:
    return RAGEngine(
        retrieval_service=retrieval_service,
        llm_factory=llm_factory,
    )
