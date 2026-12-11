"""Domain port interface for generative LLM providers."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.domain.entities.llm import (
    LLMConfig,
    LLMMessage,
    LLMProviderType,
    LLMResponse,
    ProviderConnectionResult,
    ProviderDescriptor,
)


@runtime_checkable
class LLMProvider(Protocol):
    """Adapter contract isolating RAG logic from any concrete LLM vendor."""

    provider_type: LLMProviderType

    def descriptor(self) -> ProviderDescriptor: ...

    async def generate(
        self,
        messages: list[LLMMessage],
        config: LLMConfig,
    ) -> LLMResponse: ...

    async def test_connection(self, config: LLMConfig) -> ProviderConnectionResult: ...

    async def list_models(self, config: LLMConfig) -> list[str]: ...
