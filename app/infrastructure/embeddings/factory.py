"""Factory resolving decoupled EmbeddingProvider implementations."""

from __future__ import annotations

from app.core.config import Settings
from app.core.exceptions import DomainValidationError
from app.domain.entities.project import EmbeddingProviderType
from app.domain.interfaces.embedder import EmbeddingProvider
from app.infrastructure.embeddings.ollama_embedder import OllamaEmbeddingProvider
from app.infrastructure.embeddings.openai_embedder import OpenAIEmbeddingProvider
from app.infrastructure.embeddings.sentence_transformers_embedder import (
    SentenceTransformersEmbeddingProvider,
)


class EmbeddingProviderFactory:
    """Registry/factory mapping EmbeddingProviderType to concrete adapters."""

    def __init__(
        self,
        providers: dict[EmbeddingProviderType, EmbeddingProvider] | None = None,
    ) -> None:
        self._providers: dict[EmbeddingProviderType, EmbeddingProvider] = dict(providers or {})

    def register(self, provider: EmbeddingProvider) -> None:
        self._providers[provider.provider_type] = provider

    def get_provider(self, provider_type: EmbeddingProviderType) -> EmbeddingProvider:
        provider = self._providers.get(provider_type)
        if provider is None:
            raise DomainValidationError(
                f"Embedding provider '{provider_type.value}' is not registered."
            )
        return provider

    @property
    def registered_types(self) -> list[EmbeddingProviderType]:
        return list(self._providers.keys())


def build_default_embedding_factory(settings: Settings) -> EmbeddingProviderFactory:
    """Build the default EmbeddingProviderFactory with OpenAI, Ollama, and SentenceTransformers."""
    return EmbeddingProviderFactory(
        providers={
            EmbeddingProviderType.OPENAI: OpenAIEmbeddingProvider(
                default_base_url=settings.openai_base_url,
                timeout_seconds=settings.external_request_timeout_seconds,
            ),
            EmbeddingProviderType.OLLAMA: OllamaEmbeddingProvider(
                default_base_url=settings.ollama_base_url,
                timeout_seconds=settings.external_request_timeout_seconds,
            ),
            EmbeddingProviderType.SENTENCE_TRANSFORMERS: SentenceTransformersEmbeddingProvider(),
        }
    )
