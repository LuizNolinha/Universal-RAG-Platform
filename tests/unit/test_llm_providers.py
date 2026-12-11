"""Unit tests for all 5 LLM Gateway adapters, SecretStr hygiene, and factory extensibility."""

from __future__ import annotations

import json

import httpx
import pytest
import respx
from pydantic import SecretStr

from app.core.exceptions import (
    DomainValidationError,
    ProviderAuthError,
    ProviderError,
    ProviderTimeoutError,
)
from app.domain.entities.llm import (
    LLMConfig,
    LLMMessage,
    LLMProviderType,
    LLMResponse,
    LLMRole,
    ProviderConnectionResult,
    ProviderDescriptor,
)
from app.infrastructure.llm_providers.anthropic_provider import AnthropicLLMProvider
from app.infrastructure.llm_providers.factory import LLMProviderFactory
from app.infrastructure.llm_providers.gemini_provider import GeminiLLMProvider
from app.infrastructure.llm_providers.ollama_provider import OllamaLLMProvider
from app.infrastructure.llm_providers.openai_compatible_provider import (
    OpenAICompatibleLLMProvider,
)
from app.infrastructure.llm_providers.openai_provider import OpenAILLMProvider


def _sample_messages() -> list[LLMMessage]:
    return [
        LLMMessage(role=LLMRole.SYSTEM, content="Responda apenas com base no contexto."),
        LLMMessage(role=LLMRole.USER, content="Qual o prazo?"),
    ]


@respx.mock
async def test_openai_provider_generate_and_auth_headers() -> None:
    route = respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "30 dias [S1]."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
            },
        )
    )

    provider = OpenAILLMProvider()
    config = LLMConfig(
        provider=LLMProviderType.OPENAI,
        model="gpt-4o-mini",
        api_key=SecretStr("sk-secret-openai-test-key"),
        temperature=0.2,
        max_tokens=256,
    )
    # SecretStr must never expose raw secret in repr
    assert "sk-secret-openai-test-key" not in repr(config)

    res = await provider.generate(_sample_messages(), config)
    assert res.content == "30 dias [S1]."
    assert res.provider == LLMProviderType.OPENAI
    assert res.usage.total_tokens == 25

    sent = route.calls.last.request
    assert sent.headers["Authorization"] == "Bearer sk-secret-openai-test-key"


@respx.mock
async def test_anthropic_provider_separates_system_and_uses_x_api_key() -> None:
    route = respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "claude-3-5-sonnet-latest",
                "content": [{"type": "text", "text": "Prazo de 30 dias."}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 30, "output_tokens": 8},
            },
        )
    )

    provider = AnthropicLLMProvider()
    config = LLMConfig(
        provider=LLMProviderType.ANTHROPIC,
        model="claude-3-5-sonnet-latest",
        api_key=SecretStr("sk-ant-test-key"),
        max_tokens=500,
    )
    res = await provider.generate(_sample_messages(), config)

    assert res.content == "Prazo de 30 dias."
    assert res.usage.total_tokens == 38
    req = route.calls.last.request
    assert req.headers["x-api-key"] == "sk-ant-test-key"
    assert req.headers["anthropic-version"] == "2023-06-01"

    sent_body = json.loads(req.content)
    assert sent_body["system"] == "Responda apenas com base no contexto."
    assert len(sent_body["messages"]) == 1
    assert sent_body["messages"][0]["role"] == "user"


@respx.mock
async def test_gemini_provider_uses_header_key_and_system_instruction() -> None:
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
    route = respx.post(url).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [{"text": "O prazo é 30 dias."}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 15,
                    "candidatesTokenCount": 6,
                    "totalTokenCount": 21,
                },
            },
        )
    )

    provider = GeminiLLMProvider()
    config = LLMConfig(
        provider=LLMProviderType.GEMINI,
        model="gemini-2.0-flash",
        api_key=SecretStr("AIzaSyFakeGeminiKeyForUnitTests12345"),
    )
    res = await provider.generate(_sample_messages(), config)

    assert res.content == "O prazo é 30 dias."
    assert res.usage.total_tokens == 21
    req = route.calls.last.request
    assert req.headers["x-goog-api-key"] == "AIzaSyFakeGeminiKeyForUnitTests12345"
    assert "AIzaSy" not in str(req.url)

    sent_body = json.loads(req.content)
    assert "system_instruction" in sent_body
    assert sent_body["contents"][0]["role"] == "user"
    assert "maxOutputTokens" not in sent_body["generationConfig"]


@respx.mock
async def test_gemini_provider_skips_thought_parts_and_errors_on_empty_max_tokens() -> None:
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-thinking:generateContent"
    respx.post(url).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"thought": True, "text": "raciocinio interno..."},
                                {"text": "Resposta final visivel [S1]."},
                            ]
                        },
                        "finishReason": "STOP",
                    }
                ]
            },
        )
    )
    provider = GeminiLLMProvider()
    cfg = LLMConfig(
        provider=LLMProviderType.GEMINI,
        model="gemini-thinking",
        api_key=SecretStr("AIzaSyFakeGeminiKeyForUnitTests12345"),
        max_tokens=4096,
    )
    res = await provider.generate(_sample_messages(), cfg)
    assert res.content == "Resposta final visivel [S1]."

    # Empty response when thinking exhausts max_tokens must raise clear ProviderError
    respx.post(url).mock(
        return_value=httpx.Response(
            200,
            json={"candidates": [{"content": {"role": "model"}, "finishReason": "MAX_TOKENS"}]},
        )
    )
    with pytest.raises(ProviderError, match="max_tokens"):
        await provider.generate(_sample_messages(), cfg)


@respx.mock
async def test_ollama_provider_chat_tags_and_connection_check() -> None:
    respx.post("http://ollama.local:11434/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "llama3.2",
                "message": {"role": "assistant", "content": "Resposta local Ollama."},
                "done_reason": "stop",
                "prompt_eval_count": 12,
                "eval_count": 7,
            },
        )
    )
    respx.get("http://ollama.local:11434/api/tags").mock(
        return_value=httpx.Response(
            200,
            json={"models": [{"name": "llama3.2:latest"}, {"name": "nomic-embed-text:latest"}]},
        )
    )

    provider = OllamaLLMProvider(default_base_url="http://ollama.local:11434")
    config = LLMConfig(provider=LLMProviderType.OLLAMA, model="llama3.2")

    res = await provider.generate(_sample_messages(), config)
    assert res.content == "Resposta local Ollama."
    assert res.usage.total_tokens == 19

    models = await provider.list_models(config)
    assert models == ["llama3.2:latest", "nomic-embed-text:latest"]

    conn = await provider.test_connection(config)
    assert conn.ok is True
    assert "is available" in conn.message


@respx.mock
async def test_openai_compatible_requires_base_url_and_allows_optional_token() -> None:
    provider = OpenAICompatibleLLMProvider()

    with pytest.raises(DomainValidationError, match="base_url"):
        await provider.generate(
            _sample_messages(),
            LLMConfig(provider=LLMProviderType.OPENAI_COMPATIBLE, model="local-vllm"),
        )

    route = respx.post("http://vllm.internal:8080/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "model": "qwen2.5",
                "choices": [{"message": {"content": "OK via vLLM"}, "finish_reason": "stop"}],
            },
        )
    )
    config = LLMConfig(
        provider=LLMProviderType.OPENAI_COMPATIBLE,
        model="qwen2.5",
        base_url="http://vllm.internal:8080/v1",
    )
    res = await provider.generate(_sample_messages(), config)
    assert res.content == "OK via vLLM"
    assert res.provider == LLMProviderType.OPENAI_COMPATIBLE
    assert "Authorization" not in route.calls.last.request.headers


@respx.mock
async def test_provider_error_mapping_auth_timeout_and_server_error() -> None:
    provider = OpenAILLMProvider()
    cfg = LLMConfig(
        provider=LLMProviderType.OPENAI,
        model="gpt-4o-mini",
        api_key=SecretStr("sk-invalid"),
    )

    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(401, json={"error": {"message": "Invalid API key"}})
    )
    with pytest.raises(ProviderAuthError):
        await provider.generate(_sample_messages(), cfg)

    respx.post("https://api.openai.com/v1/chat/completions").mock(
        side_effect=httpx.ReadTimeout("timed out")
    )
    with pytest.raises(ProviderTimeoutError):
        await provider.generate(_sample_messages(), cfg)

    respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(503, json={"error": {"message": "Overloaded"}})
    )
    with pytest.raises(ProviderError, match="Overloaded"):
        await provider.generate(_sample_messages(), cfg)


async def test_llm_factory_supports_registering_custom_adapter() -> None:
    class _CustomAdapter:
        provider_type = LLMProviderType.OPENAI

        def descriptor(self) -> ProviderDescriptor:
            return ProviderDescriptor(
                id="openai",
                name="Custom",
                category="llm",
                requires_api_key=False,
                supports_custom_base_url=False,
                supports_model_listing=False,
            )

        async def generate(self, messages: list[LLMMessage], config: LLMConfig) -> LLMResponse:
            return LLMResponse(
                content="custom", model=config.model, provider=self.provider_type
            )

        async def test_connection(self, config: LLMConfig) -> ProviderConnectionResult:
            return ProviderConnectionResult(
                ok=True, provider=self.provider_type, message="ok"
            )

        async def list_models(self, config: LLMConfig) -> list[str]:
            return ["custom-model"]

    factory = LLMProviderFactory()
    factory.register(_CustomAdapter())
    resolved = factory.get_provider(LLMProviderType.OPENAI)
    assert await resolved.list_models(
        LLMConfig(provider=LLMProviderType.OPENAI, model="custom-model")
    ) == ["custom-model"]
