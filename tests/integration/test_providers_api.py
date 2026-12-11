"""Integration tests for Etapa 5: /api/v1/providers catalog, models, and connection testing."""

from __future__ import annotations

import httpx
import respx
from httpx import AsyncClient


async def test_list_providers_returns_llm_and_embedding_catalog(api_client: AsyncClient) -> None:
    res = await api_client.get("/api/v1/providers")
    assert res.status_code == 200
    body = res.json()

    llm_ids = {item["id"] for item in body["llm_providers"]}
    assert llm_ids == {"openai", "anthropic", "gemini", "ollama", "openai_compatible"}

    emb_ids = {item["id"] for item in body["embedding_providers"]}
    assert emb_ids == {"openai", "ollama", "sentence_transformers"}


@respx.mock
async def test_available_models_and_test_connection_endpoints(api_client: AsyncClient) -> None:
    respx.get("http://ollama.test:11434/api/tags").mock(
        return_value=httpx.Response(
            200,
            json={"models": [{"name": "mistral:latest"}, {"name": "llama3.2:latest"}]},
        )
    )

    models_res = await api_client.get(
        "/api/v1/providers/available-models",
        params={"provider": "ollama", "base_url": "http://ollama.test:11434"},
    )
    assert models_res.status_code == 200
    assert models_res.json()["models"] == ["llama3.2:latest", "mistral:latest"]
    assert models_res.json()["total"] == 2

    conn_res = await api_client.post(
        "/api/v1/providers/test-connection",
        json={
            "provider": "ollama",
            "model": "llama3.2",
            "base_url": "http://ollama.test:11434",
        },
    )
    assert conn_res.status_code == 200
    assert conn_res.json()["ok"] is True

    # Auth failure against OpenAI must return 401 and never echo the API key
    respx.get("https://api.openai.com/v1/models").mock(return_value=httpx.Response(401))
    bad_key = "sk-super-secret-do-not-echo-999"
    fail_res = await api_client.post(
        "/api/v1/providers/test-connection",
        json={
            "provider": "openai",
            "model": "gpt-4o-mini",
            "api_key": bad_key,
        },
    )
    assert fail_res.status_code == 401
    assert fail_res.json()["error"]["code"] == "provider_auth_error"
    assert bad_key not in fail_res.text
