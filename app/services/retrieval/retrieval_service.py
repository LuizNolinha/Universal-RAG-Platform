"""LLM-independent RetrievalService querying a Project's vector collection."""

from __future__ import annotations

import time

from app.core.exceptions import ResourceNotFoundError
from app.core.logging import get_logger
from app.domain.entities.retrieval import SearchQuery, SearchResult
from app.domain.interfaces.repositories import ProjectRepository
from app.domain.interfaces.retriever import Reranker
from app.domain.interfaces.vector_store import VectorStore
from app.infrastructure.embeddings.base import validate_embeddings
from app.infrastructure.embeddings.factory import EmbeddingProviderFactory

logger = get_logger(__name__)


class RetrievalService:
    """Semantic vector retrieval scoped strictly to a Project, independent of any LLM."""

    def __init__(
        self,
        *,
        project_repo: ProjectRepository,
        vector_store: VectorStore,
        embedding_factory: EmbeddingProviderFactory,
        reranker: Reranker | None = None,
    ) -> None:
        self._project_repo = project_repo
        self._vector_store = vector_store
        self._embedding_factory = embedding_factory
        self._reranker = reranker

    async def retrieve(
        self,
        query: SearchQuery,
        *,
        embedding_api_key: str | None = None,
    ) -> SearchResult:
        """Embed the query using the Project's pinned model and search ChromaDB."""
        started = time.perf_counter()

        project = await self._project_repo.get_by_id(query.project_id)
        if project is None:
            raise ResourceNotFoundError(f"Project '{query.project_id}' not found.")

        embedder = self._embedding_factory.get_provider(project.embedding_config.provider)
        query_vector = await embedder.embed_query(
            query.query,
            model=project.embedding_config.model,
            api_key=embedding_api_key,
            base_url=project.embedding_config.base_url,
        )

        # Enforce exact vector space compatibility with the project's collection.
        validate_embeddings(
            [query_vector],
            expected_count=1,
            expected_dimension=project.embedding_config.dimension,
        )

        vector_filters = query.filters.to_vector_filters() if query.filters else None
        # Fetch slightly more candidates if a reranker is attached so reranking has room.
        candidate_k = query.top_k * 2 if self._reranker is not None else query.top_k

        retrieved = await self._vector_store.similarity_search(
            collection_name=project.collection_name,
            query_embedding=query_vector,
            top_k=candidate_k,
            score_threshold=query.score_threshold,
            filters=vector_filters or None,
        )

        if self._reranker is not None and retrieved:
            retrieved = await self._reranker.rerank(
                query.query,
                retrieved,
                top_k=query.top_k,
            )
            if query.score_threshold is not None:
                retrieved = [
                    item for item in retrieved if item.relevance_score >= query.score_threshold
                ]
        else:
            retrieved = retrieved[: query.top_k]

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.info(
            "semantic_search_completed",
            project_id=project.id,
            embedding_model=project.embedding_config.model,
            top_k=query.top_k,
            returned=len(retrieved),
            search_time_ms=elapsed_ms,
        )

        return SearchResult(
            project_id=project.id,
            project_name=project.name,
            query=query.query,
            embedding_model=project.embedding_config.model,
            results=retrieved,
            total_found=len(retrieved),
            search_time_ms=elapsed_ms,
        )
