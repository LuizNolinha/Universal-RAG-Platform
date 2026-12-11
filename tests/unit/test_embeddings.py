"""Unit tests for OpenAI, Ollama, and SentenceTransformers embedding providers."""

from __future__ import annotations

import httpx
import pytest
import respx

from app.core.exceptions import (
    EmbeddingDimensionMismatchError,
    ProviderAuthError,
    ProviderError,
    ProviderTimeoutError,
)
from app.infrastructure.embeddings.base import validate_embeddings
from app.infrastructure.embeddings.ollama_embedder import OllamaEmbeddingProvider
from app.infrastructure.embeddings.openai_embedder import OpenAIEmbeddingProvider
from app.infrastructure.embeddings.sentence_transformers_embedder import (
    SentenceTransformersEmbeddingProvider,
)


@respx.mock
async def test_openai_embedder_batches_and_orders_responses() -> None:
    route = respx.post("https://api.openai.com/v1/embeddings").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "data": [
                        {"index": 1, "embedding": [0.2, 0.8]},
                        {"index": 0, "embedding": [0.9, 0.1]},
                    ]
                },
            ),
            httpx.Response(
                200,
                json={"data": [{"index": 0, "embedding": [0.5, 0.5]}]},
            ),
        ]
    )

    provider = OpenAIEmbeddingProvider(retry_base_delay=0.0)
    vectors = await provider.embed_texts(
        ["texto 1", "texto 2", "texto 3"],
        model="text-embedding-3-small",
        api_key="sk-test-fake-key-1234567890",
        batch_size=2,
    )

    assert route.call_count == 2
    assert vectors == [[0.9, 0.1], [0.2, 0.8], [0.5, 0.5]]


@respx.mock
async def test_openai_embedder_retries_on_429_and_maps_auth_and_timeout() -> None:
    respx.post("https://api.openai.com/v1/embeddings").mock(
        side_effect=[
            httpx.Response(429, json={"error": "rate_limit"}),
            httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]}),
        ]
    )
    provider = OpenAIEmbeddingProvider(retry_base_delay=0.0)
    vec = await provider.embed_query("consulta", model="text-embedding-3-small", api_key="sk-test")
    assert vec == [1.0, 0.0]

    # Auth error on 401
    respx.post("https://api.openai.com/v1/embeddings").mock(return_value=httpx.Response(401))
    with pytest.raises(ProviderAuthError):
        await provider.embed_query("consulta", model="text-embedding-3-small", api_key="sk-bad")

    # Timeout mapping
    respx.post("https://api.openai.com/v1/embeddings").mock(
        side_effect=httpx.ReadTimeout("timeout")
    )
    with pytest.raises(ProviderTimeoutError):
        await provider.embed_query("consulta", model="text-embedding-3-small", api_key="sk-test")


@respx.mock
async def test_ollama_embedder_batches_via_api_embed() -> None:
    route = respx.post("http://ollama.local:11434/api/embed").mock(
        return_value=httpx.Response(
            200,
            json={"embeddings": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]},
        )
    )
    provider = OllamaEmbeddingProvider(
        default_base_url="http://ollama.local:11434",
        retry_base_delay=0.0,
    )
    vectors = await provider.embed_texts(["a", "b"], model="nomic-embed-text", batch_size=10)
    assert route.call_count == 1
    assert vectors == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]


async def test_sentence_transformers_provider_caches_model_and_encodes() -> None:
    load_calls: list[str] = []

    class _FakeSTModel:
        def encode(self, batch: list[str], normalize_embeddings: bool = True) -> list[list[float]]:
            return [[float(len(item)), 1.0, 0.0] for item in batch]

    def _loader(name: str) -> _FakeSTModel:
        load_calls.append(name)
        return _FakeSTModel()

    provider = SentenceTransformersEmbeddingProvider(model_loader=_loader)
    vecs_a = await provider.embed_texts(["oi", "mundo"], model="mini-model", batch_size=2)
    vec_q = await provider.embed_query("teste", model="mini-model")

    assert load_calls == ["mini-model"]  # Cached after first load
    assert vecs_a == [[2.0, 1.0, 0.0], [5.0, 1.0, 0.0]]
    assert vec_q == [5.0, 1.0, 0.0]


def test_validate_embeddings_enforces_dimension_and_finiteness() -> None:
    dim = validate_embeddings(
        [[0.1, 0.2], [0.3, 0.4]],
        expected_count=2,
        expected_dimension=2,
    )
    assert dim == 2

    with pytest.raises(EmbeddingDimensionMismatchError):
        validate_embeddings([[0.1, 0.2, 0.3]], expected_count=1, expected_dimension=2)

    with pytest.raises(ProviderError):
        validate_embeddings([[float("nan"), 0.2]], expected_count=1)
