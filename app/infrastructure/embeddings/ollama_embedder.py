"""Ollama local embedding provider adapter using async httpx."""

from __future__ import annotations

from typing import Any

import httpx

from app.core.exceptions import ProviderError
from app.domain.entities.project import EmbeddingProviderType
from app.infrastructure.embeddings.base import (
    iter_batches,
    post_json_with_retry,
    validate_embeddings,
)


class OllamaEmbeddingProvider:
    """Generates embeddings locally via Ollama /api/embed with batching."""

    provider_type: EmbeddingProviderType = EmbeddingProviderType.OLLAMA

    def __init__(
        self,
        *,
        default_base_url: str = "http://localhost:11434",
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
        retry_base_delay: float = 0.25,
    ) -> None:
        self._default_base_url = default_base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay

    async def embed_texts(
        self,
        texts: list[str],
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        batch_size: int = 32,
    ) -> list[list[float]]:
        if not texts:
            return []

        endpoint = f"{(base_url or self._default_base_url).rstrip('/')}/api/embed"
        all_vectors: list[list[float]] = []

        async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
            for batch in iter_batches(texts, batch_size):
                response = await post_json_with_retry(
                    client,
                    endpoint,
                    json_payload={"model": model, "input": batch},
                    provider_name="Ollama",
                    max_retries=self._max_retries,
                    base_delay_seconds=self._retry_base_delay,
                )
                payload: dict[str, Any] = response.json()
                raw_embeddings = payload.get("embeddings")
                if raw_embeddings is None and "embedding" in payload:
                    raw_embeddings = [payload["embedding"]]

                if not isinstance(raw_embeddings, list):
                    raise ProviderError("Ollama embeddings response missing 'embeddings' field.")

                batch_vectors = [
                    [float(val) for val in vector] for vector in raw_embeddings
                ]
                validate_embeddings(batch_vectors, expected_count=len(batch))
                all_vectors.extend(batch_vectors)

        validate_embeddings(all_vectors, expected_count=len(texts))
        return all_vectors

    async def embed_query(
        self,
        query: str,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> list[float]:
        vectors = await self.embed_texts(
            [query], model=model, api_key=api_key, base_url=base_url, batch_size=1
        )
        return vectors[0]
