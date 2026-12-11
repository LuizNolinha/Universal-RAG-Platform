"""Domain port interface for decoupled embedding providers."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.domain.entities.project import EmbeddingProviderType


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Contract for generating vector embeddings independent of LLM providers."""

    provider_type: EmbeddingProviderType

    async def embed_texts(
        self,
        texts: list[str],
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        batch_size: int = 32,
    ) -> list[list[float]]: ...

    async def embed_query(
        self,
        query: str,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> list[float]: ...
