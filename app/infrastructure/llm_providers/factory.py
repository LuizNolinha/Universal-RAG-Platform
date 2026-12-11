"""Extensible LLMProviderFactory registering generative provider adapters."""

from __future__ import annotations

from app.core.config import Settings
from app.core.exceptions import DomainValidationError
from app.domain.entities.llm import LLMProviderType, ProviderDescriptor
from app.domain.interfaces.llm_provider import LLMProvider
from app.infrastructure.llm_providers.anthropic_provider import AnthropicLLMProvider
from app.infrastructure.llm_providers.gemini_provider import GeminiLLMProvider
from app.infrastructure.llm_providers.ollama_provider import OllamaLLMProvider
from app.infrastructure.llm_providers.openai_compatible_provider import (
    OpenAICompatibleLLMProvider,
)
from app.infrastructure.llm_providers.openai_provider import OpenAILLMProvider


class LLMProviderFactory:
    """Registry/factory allowing new LLM adapters without touching core RAG logic."""

    def __init__(
        self,
        providers: dict[LLMProviderType, LLMProvider] | None = None,
    ) -> None:
        self._providers: dict[LLMProviderType, LLMProvider] = dict(providers or {})

    def register(self, provider: LLMProvider) -> None:
        self._providers[provider.provider_type] = provider

    def get_provider(self, provider_type: LLMProviderType) -> LLMProvider:
        provider = self._providers.get(provider_type)
        if provider is None:
            raise DomainValidationError(
                f"LLM provider '{provider_type.value}' is not registered."
            )
        return provider

    def list_descriptors(self) -> list[ProviderDescriptor]:
        return [provider.descriptor() for provider in self._providers.values()]


def build_default_llm_factory(settings: Settings) -> LLMProviderFactory:
    """Create the default LLMProviderFactory with all 5 initial provider adapters."""
    timeout = settings.external_request_timeout_seconds
    return LLMProviderFactory(
        providers={
            LLMProviderType.OPENAI: OpenAILLMProvider(
                default_base_url=settings.openai_base_url,
                default_timeout_seconds=timeout,
            ),
            LLMProviderType.ANTHROPIC: AnthropicLLMProvider(
                default_base_url=settings.anthropic_base_url,
                default_timeout_seconds=timeout,
            ),
            LLMProviderType.GEMINI: GeminiLLMProvider(
                default_base_url=settings.gemini_base_url,
                default_timeout_seconds=timeout,
            ),
            LLMProviderType.OLLAMA: OllamaLLMProvider(
                default_base_url=settings.ollama_base_url,
                default_timeout_seconds=max(timeout, 120.0),
            ),
            LLMProviderType.OPENAI_COMPATIBLE: OpenAICompatibleLLMProvider(
                default_timeout_seconds=timeout,
            ),
        }
    )
