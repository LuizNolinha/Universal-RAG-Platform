"""Providers domain endpoints: catalog, available models, and connection testing."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header, Query
from pydantic import SecretStr

from app.api.dependencies import get_provider_service
from app.api.schemas.provider import (
    AvailableModelsResponse,
    ProviderDescriptorResponse,
    ProvidersCatalogResponse,
    ProviderTestConnectionRequest,
    ProviderTestConnectionResponse,
)
from app.domain.entities.llm import LLMProviderType
from app.services.provider_service import ProviderService

router = APIRouter(prefix="/providers", tags=["Providers"])


@router.get(
    "",
    response_model=ProvidersCatalogResponse,
    summary="List supported LLM and Embedding providers and their required settings",
)
async def list_providers(
    service: ProviderService = Depends(get_provider_service),
) -> ProvidersCatalogResponse:
    llm_list, emb_list = service.list_providers()
    return ProvidersCatalogResponse(
        llm_providers=[ProviderDescriptorResponse.from_entity(p) for p in llm_list],
        embedding_providers=[ProviderDescriptorResponse.from_entity(p) for p in emb_list],
    )


@router.get(
    "/available-models",
    response_model=AvailableModelsResponse,
    summary="List models available on a given LLM provider (e.g., local Ollama models)",
)
async def list_available_models(
    provider: LLMProviderType = Query(..., description="Target LLM provider"),
    base_url: str | None = Query(default=None, description="Optional custom base URL"),
    x_provider_api_key: str | None = Header(default=None, alias="X-Provider-API-Key"),
    service: ProviderService = Depends(get_provider_service),
) -> AvailableModelsResponse:
    secret_key = SecretStr(x_provider_api_key) if x_provider_api_key else None
    models = await service.list_available_models(
        provider=provider,
        base_url=base_url,
        api_key=secret_key,
    )
    return AvailableModelsResponse(provider=provider, models=models, total=len(models))


@router.post(
    "/test-connection",
    response_model=ProviderTestConnectionResponse,
    summary="Test connectivity and credentials against an LLM provider",
)
async def test_provider_connection(
    payload: ProviderTestConnectionRequest,
    x_provider_api_key: str | None = Header(default=None, alias="X-Provider-API-Key"),
    service: ProviderService = Depends(get_provider_service),
) -> ProviderTestConnectionResponse:
    config = payload.to_llm_config()
    if config.api_key is None and x_provider_api_key:
        config = config.model_copy(update={"api_key": SecretStr(x_provider_api_key)})
    result = await service.test_connection(config)
    return ProviderTestConnectionResponse.from_entity(result)
