"""Extensible Hybrid Retrieval foundation (BM25 + Vector Search via Reciprocal Rank Fusion)."""

from __future__ import annotations

import time

from app.core.exceptions import NotImplementedFeatureError, ResourceNotFoundError
from app.domain.entities.chunk import RetrievedChunk
from app.domain.entities.retrieval import SearchQuery, SearchResult
from app.domain.interfaces.repositories import ProjectRepository
from app.domain.interfaces.retriever import LexicalIndex, Reranker
from app.services.retrieval.retrieval_service import RetrievalService


def fuse_rankings_rrf(
    *,
    vector_results: list[RetrievedChunk],
    lexical_results: list[RetrievedChunk],
    vector_weight: float = 0.7,
    lexical_weight: float = 0.3,
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Combine dense and lexical rankings using weighted Reciprocal Rank Fusion (RRF)."""
    chunk_by_id: dict[str, RetrievedChunk] = {}
    scores: dict[str, float] = {}

    for rank, item in enumerate(vector_results, start=1):
        cid = item.chunk.id
        chunk_by_id[cid] = item
        scores[cid] = scores.get(cid, 0.0) + vector_weight / (rrf_k + rank)

    for rank, item in enumerate(lexical_results, start=1):
        cid = item.chunk.id
        chunk_by_id.setdefault(cid, item)
        scores[cid] = scores.get(cid, 0.0) + lexical_weight / (rrf_k + rank)

    if not scores:
        return []

    # Normalize fused scores to [0, 1] relative to theoretical rank-1 maximum.
    max_possible = (vector_weight + lexical_weight) / (rrf_k + 1)
    ordered_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_k]

    fused: list[RetrievedChunk] = []
    for cid in ordered_ids:
        norm_score = round(min(1.0, scores[cid] / max_possible), 6) if max_possible > 0 else 0.0
        fused.append(
            RetrievedChunk(
                chunk=chunk_by_id[cid].chunk,
                relevance_score=norm_score,
            )
        )
    return fused


class HybridRetriever:
    """Combines vector retrieval with an optional LexicalIndex (e.g., BM25) via RRF."""

    def __init__(
        self,
        *,
        project_repo: ProjectRepository,
        vector_retriever: RetrievalService,
        lexical_index: LexicalIndex | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self._project_repo = project_repo
        self._vector_retriever = vector_retriever
        self._lexical_index = lexical_index
        self._reranker = reranker

    async def retrieve_hybrid(
        self,
        query: SearchQuery,
        *,
        vector_weight: float = 0.7,
        lexical_weight: float = 0.3,
        embedding_api_key: str | None = None,
    ) -> SearchResult:
        """Run dense + lexical search and fuse results via RRF."""
        if self._lexical_index is None:
            raise NotImplementedFeatureError(
                "Hybrid search requires a configured LexicalIndex adapter (e.g., BM25). "
                "Use POST /api/v1/search for vector similarity search."
            )

        started = time.perf_counter()
        project = await self._project_repo.get_by_id(query.project_id)
        if project is None:
            raise ResourceNotFoundError(f"Project '{query.project_id}' not found.")

        expanded_query = query.model_copy(
            update={"top_k": max(query.top_k * 2, 10), "score_threshold": None}
        )
        vector_res = await self._vector_retriever.retrieve(
            expanded_query,
            embedding_api_key=embedding_api_key,
        )
        filters = query.filters.to_vector_filters() if query.filters else None
        lexical_res = await self._lexical_index.search(
            collection_name=project.collection_name,
            query_text=query.query,
            top_k=expanded_query.top_k,
            filters=filters or None,
        )

        fused = fuse_rankings_rrf(
            vector_results=vector_res.results,
            lexical_results=lexical_res,
            vector_weight=vector_weight,
            lexical_weight=lexical_weight,
            top_k=query.top_k * 2 if self._reranker is not None else query.top_k,
        )

        if self._reranker is not None and fused:
            fused = await self._reranker.rerank(query.query, fused, top_k=query.top_k)
        else:
            fused = fused[: query.top_k]

        if query.score_threshold is not None:
            fused = [item for item in fused if item.relevance_score >= query.score_threshold]

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        return SearchResult(
            project_id=project.id,
            project_name=project.name,
            query=query.query,
            embedding_model=project.embedding_config.model,
            results=fused,
            total_found=len(fused),
            search_time_ms=elapsed_ms,
        )
