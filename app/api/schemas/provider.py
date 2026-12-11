"""Separate Pydantic Request and Response schemas for LLM & Embedding Providers."""

from __future__ import annotations

from pydantic import BaseModel, Field, SecretStr

from app.domain.entities.llm import (
    LLMConfig,
    LLMProviderType,
    ProviderConnectionResult,
    ProviderDescriptor,
)


class ProviderDescriptorResponse(BaseModel):
    id: str
    name: str
    category: str
    requires_api_key: bool
    supports_custom_base_url: bool
    supports_model_listing: bool
    default_base_url: str | None = None

    @classmethod
    def from_entity(cls, entity: ProviderDescriptor) -> ProviderDescriptorResponse:
        return cls(**entity.model_dump())


class ProvidersCatalogResponse(BaseModel):
    llm_providers: list[ProviderDescriptorResponse]
    embedding_providers: list[ProviderDescriptorResponse]


class AvailableModelsResponse(BaseModel):
    provider: LLMProviderType
    models: list[str]
    total: int


class ProviderTestConnectionRequest(BaseModel):
    """Credentials are wrapped in SecretStr and never persisted or echoed back."""

    provider: LLMProviderType
    model: str = Field(default="default", min_length=1, max_length=200)
    api_key: SecretStr | None = None
    base_url: str | None = Field(default=None, max_length=500)
    timeout_seconds: float | None = Field(default=15.0, gt=0.0, le=120.0)

    def to_llm_config(self) -> LLMConfig:
        return LLMConfig(
            provider=self.provider,
            model=self.model,
            api_key=self.api_key,
            base_url=self.base_url,
            timeout_seconds=self.timeout_seconds,
        )


class ProviderTestConnectionResponse(BaseModel):
    ok: bool
    provider: LLMProviderType
    model: str | None = None
    latency_ms: float
    message: str

    @classmethod
    def from_entity(cls, entity: ProviderConnectionResult) -> ProviderTestConnectionResponse:
        return cls(**entity.model_dump())
