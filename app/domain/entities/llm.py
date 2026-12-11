"""LLM Gateway domain entities with SecretStr credential protection."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, SecretStr


class LLMProviderType(StrEnum):
    """Supported generative LLM provider adapters."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    OLLAMA = "ollama"
    OPENAI_COMPATIBLE = "openai_compatible"


class LLMRole(StrEnum):
    """Standardized chat message roles."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class LLMMessage(BaseModel):
    """Provider-agnostic chat message."""

    role: LLMRole
    content: str = Field(min_length=1)


class LLMConfig(BaseModel):
    """Per-request LLM configuration. Credentials use SecretStr and are never stored."""

    provider: LLMProviderType
    model: str = Field(min_length=1, max_length=200)
    api_key: SecretStr | None = None
    base_url: str | None = Field(default=None, max_length=500)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    timeout_seconds: float | None = Field(default=None, gt=0.0, le=300.0)


class LLMUsage(BaseModel):
    """Token accounting returned when provided by the upstream model API."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class LLMResponse(BaseModel):
    """Normalized generative response returned by any LLMProvider adapter."""

    content: str
    model: str
    provider: LLMProviderType
    finish_reason: str | None = None
    usage: LLMUsage = Field(default_factory=LLMUsage)
    latency_ms: float = 0.0


class ProviderConnectionResult(BaseModel):
    """Result of testing connectivity and credentials against a provider."""

    ok: bool
    provider: LLMProviderType
    model: str | None = None
    latency_ms: float = 0.0
    message: str


class ProviderDescriptor(BaseModel):
    """Metadata describing a registered provider's capabilities and required settings."""

    id: str
    name: str
    category: str  # "llm" or "embedding"
    requires_api_key: bool
    supports_custom_base_url: bool
    supports_model_listing: bool
    default_base_url: str | None = None
