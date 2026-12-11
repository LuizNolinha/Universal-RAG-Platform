"""Search domain endpoints: direct LLM-free semantic search and hybrid search contract."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header

from app.api.dependencies import get_hybrid_retriever, get_retrieval_service
from app.api.schemas.search import HybridSearchRequest, SearchRequest, SearchResponse
from app.services.retrieval.hybrid import HybridRetriever
from app.services.retrieval.retrieval_service import RetrievalService

router = APIRouter(prefix="/search", tags=["Search"])


@router.post(
    "",
    response_model=SearchResponse,
    summary="Perform direct semantic vector search on a Project without invoking any LLM",
)
async def semantic_search(
    payload: SearchRequest,
    x_embedding_api_key: str | None = Header(default=None, alias="X-Embedding-API-Key"),
    service: RetrievalService = Depends(get_retrieval_service),
) -> SearchResponse:
    result = await service.retrieve(
        payload.to_domain(),
        embedding_api_key=x_embedding_api_key,
    )
    return SearchResponse.from_entity(result, include_scores=payload.include_scores)


@router.post(
    "/hybrid",
    response_model=SearchResponse,
    summary="Hybrid search combining Vector Search + Lexical BM25 via RRF (extensible)",
)
async def hybrid_search(
    payload: HybridSearchRequest,
    x_embedding_api_key: str | None = Header(default=None, alias="X-Embedding-API-Key"),
    service: HybridRetriever = Depends(get_hybrid_retriever),
) -> SearchResponse:
    result = await service.retrieve_hybrid(
        payload.to_domain(),
        vector_weight=payload.vector_weight,
        lexical_weight=payload.lexical_weight,
        embedding_api_key=x_embedding_api_key,
    )
    return SearchResponse.from_entity(result, include_scores=payload.include_scores)
