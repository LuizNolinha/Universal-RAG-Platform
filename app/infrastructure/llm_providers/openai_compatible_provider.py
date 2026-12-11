"""OpenAI-compatible LLM provider adapter for custom endpoints (vLLM, LM Studio, Groq, etc.)."""

from __future__ import annotations

from app.core.exceptions import DomainValidationError
from app.domain.entities.llm import (
    LLMConfig,
    LLMMessage,
    LLMProviderType,
    LLMResponse,
    ProviderConnectionResult,
    ProviderDescriptor,
)
from app.infrastructure.llm_providers.openai_provider import OpenAILLMProvider


class OpenAICompatibleLLMProvider(OpenAILLMProvider):
    """Calls any custom OpenAI-compatible base URL with optional Bearer token."""

    provider_type: LLMProviderType = LLMProviderType.OPENAI_COMPATIBLE

    def __init__(self, *, default_timeout_seconds: float = 60.0) -> None:
        super().__init__(default_base_url="", default_timeout_seconds=default_timeout_seconds)

    def descriptor(self) -> ProviderDescriptor:
        return ProviderDescriptor(
            id=self.provider_type.value,
            name="OpenAI-Compatible (Custom URL)",
            category="llm",
            requires_api_key=False,
            supports_custom_base_url=True,
            supports_model_listing=True,
            default_base_url=None,
        )

    def _resolve_base_url(self, config: LLMConfig) -> str:
        if not config.base_url or not config.base_url.strip():
            raise DomainValidationError(
                "openai_compatible provider requires a custom 'base_url'."
            )
        return config.base_url.strip().rstrip("/")

    def _build_headers(self, config: LLMConfig, *, require_key: bool = False) -> dict[str, str]:
        return super()._build_headers(config, require_key=False)

    async def generate(
        self,
        messages: list[LLMMessage],
        config: LLMConfig,
    ) -> LLMResponse:
        response = await super().generate(messages, config)
        return response.model_copy(update={"provider": self.provider_type})

    async def test_connection(self, config: LLMConfig) -> ProviderConnectionResult:
        result = await super().test_connection(config)
        return result.model_copy(update={"provider": self.provider_type})
