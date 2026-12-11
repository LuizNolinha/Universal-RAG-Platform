"""RAG domain endpoint: grounded generation with verified citations."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header

from app.api.dependencies import get_rag_engine
from app.api.schemas.rag import RAGQueryRequest, RAGQueryResponse
from app.services.rag.rag_service import RAGEngine

router = APIRouter(prefix="/rag", tags=["RAG"])


@router.post(
    "/query",
    response_model=RAGQueryResponse,
    summary="Execute grounded RAG query over a Project using any configured LLM provider",
)
async def rag_query(
    payload: RAGQueryRequest,
    x_provider_api_key: str | None = Header(default=None, alias="X-Provider-API-Key"),
    x_embedding_api_key: str | None = Header(default=None, alias="X-Embedding-API-Key"),
    engine: RAGEngine = Depends(get_rag_engine),
) -> RAGQueryResponse:
    domain_query = payload.to_domain(header_provider_api_key=x_provider_api_key)
    result = await engine.query(
        domain_query,
        embedding_api_key=x_embedding_api_key,
    )
    return RAGQueryResponse.from_entity(result)
