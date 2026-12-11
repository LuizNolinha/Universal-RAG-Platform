"""Local Sentence Transformers embedding provider with lazy caching."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from app.core.exceptions import ProviderError
from app.domain.entities.project import EmbeddingProviderType
from app.infrastructure.embeddings.base import iter_batches, validate_embeddings


def _default_model_loader(model_name: str) -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ProviderError(
            "sentence-transformers is not installed. "
            "Install with `pip install -e \".[local-embeddings]\"` or use Ollama/OpenAI."
        ) from exc
    return SentenceTransformer(model_name)


class SentenceTransformersEmbeddingProvider:
    """Runs local Sentence Transformers models in a worker thread with model caching."""

    provider_type: EmbeddingProviderType = EmbeddingProviderType.SENTENCE_TRANSFORMERS

    def __init__(
        self,
        *,
        model_loader: Callable[[str], Any] | None = None,
    ) -> None:
        self._model_loader = model_loader or _default_model_loader
        self._cache: dict[str, Any] = {}

    def _get_model(self, model_name: str) -> Any:
        if model_name not in self._cache:
            self._cache[model_name] = self._model_loader(model_name)
        return self._cache[model_name]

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

        def _encode_all() -> list[list[float]]:
            st_model = self._get_model(model)
            vectors: list[list[float]] = []
            for batch in iter_batches(texts, batch_size):
                encoded = st_model.encode(batch, normalize_embeddings=True)
                for row in encoded:
                    raw_row = row.tolist() if hasattr(row, "tolist") else list(row)
                    vectors.append([float(val) for val in raw_row])
            return vectors

        try:
            all_vectors = await asyncio.to_thread(_encode_all)
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(
                f"SentenceTransformers encoding failed for model '{model}': {exc}"
            ) from exc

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
        vectors = await self.embed_texts([query], model=model, batch_size=1)
        return vectors[0]
