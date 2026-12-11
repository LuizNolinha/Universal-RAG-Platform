"""OpenAI embedding provider adapter using async httpx."""

from __future__ import annotations

import os
from typing import Any

import httpx

from app.core.exceptions import ProviderAuthError, ProviderError
from app.domain.entities.project import EmbeddingProviderType
from app.infrastructure.embeddings.base import (
    iter_batches,
    post_json_with_retry,
    validate_embeddings,
)


class OpenAIEmbeddingProvider:
    """Calls OpenAI-compatible /embeddings endpoint with batching and retries."""

    provider_type: EmbeddingProviderType = EmbeddingProviderType.OPENAI

    def __init__(
        self,
        *,
        default_base_url: str = "https://api.openai.com/v1",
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

        resolved_key = (api_key or os.getenv("OPENAI_API_KEY") or "").strip()
        if not resolved_key:
            raise ProviderAuthError(
                "OpenAI embedding provider requires an API key "
                "(pass X-Embedding-API-Key header or set OPENAI_API_KEY)."
            )

        endpoint = f"{(base_url or self._default_base_url).rstrip('/')}/embeddings"
        headers = {
            "Authorization": f"Bearer {resolved_key}",
            "Content-Type": "application/json",
        }

        all_vectors: list[list[float]] = []
        async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
            for batch in iter_batches(texts, batch_size):
                response = await post_json_with_retry(
                    client,
                    endpoint,
                    json_payload={"model": model, "input": batch},
                    headers=headers,
                    provider_name="OpenAI",
                    max_retries=self._max_retries,
                    base_delay_seconds=self._retry_base_delay,
                )
                payload: dict[str, Any] = response.json()
                data_items = payload.get("data")
                if not isinstance(data_items, list):
                    raise ProviderError("OpenAI embeddings response missing 'data' list.")

                ordered = sorted(data_items, key=lambda item: int(item.get("index", 0)))
                batch_vectors = [
                    [float(val) for val in item["embedding"]] for item in ordered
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
