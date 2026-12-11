"""Application service exposing LLM & Embedding provider catalog, models, and health tests."""

from __future__ import annotations

from pydantic import SecretStr

from app.core.config import Settings
from app.domain.entities.llm import (
    LLMConfig,
    LLMProviderType,
    ProviderConnectionResult,
    ProviderDescriptor,
)
from app.domain.entities.project import EmbeddingProviderType
from app.infrastructure.embeddings.factory import EmbeddingProviderFactory
from app.infrastructure.llm_providers.factory import LLMProviderFactory


class ProviderService:
    """Coordinates provider discovery, model listing, and connection testing."""

    def __init__(
        self,
        *,
        llm_factory: LLMProviderFactory,
        embedding_factory: EmbeddingProviderFactory,
        settings: Settings,
    ) -> None:
        self._llm_factory = llm_factory
        self._embedding_factory = embedding_factory
        self._settings = settings

    def list_providers(self) -> tuple[list[ProviderDescriptor], list[ProviderDescriptor]]:
        """Return registered LLM providers and Embedding providers separately."""
        llm_descriptors = self._llm_factory.list_descriptors()

        embedding_meta: dict[EmbeddingProviderType, ProviderDescriptor] = {
            EmbeddingProviderType.SENTENCE_TRANSFORMERS: ProviderDescriptor(
                id=EmbeddingProviderType.SENTENCE_TRANSFORMERS.value,
                name="Sentence Transformers (Local)",
                category="embedding",
                requires_api_key=False,
                supports_custom_base_url=False,
                supports_model_listing=False,
                default_base_url=None,
            ),
            EmbeddingProviderType.OLLAMA: ProviderDescriptor(
                id=EmbeddingProviderType.OLLAMA.value,
                name="Ollama Embeddings (Local)",
                category="embedding",
                requires_api_key=False,
                supports_custom_base_url=True,
                supports_model_listing=True,
                default_base_url=self._settings.ollama_base_url,
            ),
            EmbeddingProviderType.OPENAI: ProviderDescriptor(
                id=EmbeddingProviderType.OPENAI.value,
                name="OpenAI Embeddings",
                category="embedding",
                requires_api_key=True,
                supports_custom_base_url=True,
                supports_model_listing=True,
                default_base_url=self._settings.openai_base_url,
            ),
        }
        embedding_descriptors = [
            embedding_meta[ptype]
            for ptype in self._embedding_factory.registered_types
            if ptype in embedding_meta
        ]
        return llm_descriptors, embedding_descriptors

    async def list_available_models(
        self,
        *,
        provider: LLMProviderType,
        base_url: str | None = None,
        api_key: SecretStr | None = None,
    ) -> list[str]:
        adapter = self._llm_factory.get_provider(provider)
        config = LLMConfig(
            provider=provider,
            model="default",
            api_key=api_key,
            base_url=base_url,
        )
        return await adapter.list_models(config)

    async def test_connection(self, config: LLMConfig) -> ProviderConnectionResult:
        adapter = self._llm_factory.get_provider(config.provider)
        return await adapter.test_connection(config)
