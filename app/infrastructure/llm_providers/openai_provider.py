"""OpenAI Chat Completions LLM provider adapter."""

from __future__ import annotations

from typing import Any

from app.core.exceptions import ProviderAuthError, ProviderError
from app.domain.entities.llm import (
    LLMConfig,
    LLMMessage,
    LLMProviderType,
    LLMResponse,
    LLMUsage,
    ProviderConnectionResult,
    ProviderDescriptor,
)
from app.infrastructure.llm_providers.base import resolve_api_key, send_llm_request


class OpenAILLMProvider:
    """Adapter for OpenAI /chat/completions and /models endpoints."""

    provider_type: LLMProviderType = LLMProviderType.OPENAI

    def __init__(
        self,
        *,
        default_base_url: str = "https://api.openai.com/v1",
        default_timeout_seconds: float = 60.0,
    ) -> None:
        self._default_base_url = default_base_url.rstrip("/")
        self._default_timeout = default_timeout_seconds

    def descriptor(self) -> ProviderDescriptor:
        return ProviderDescriptor(
            id=self.provider_type.value,
            name="OpenAI",
            category="llm",
            requires_api_key=True,
            supports_custom_base_url=True,
            supports_model_listing=True,
            default_base_url=self._default_base_url,
        )

    def _build_headers(self, config: LLMConfig, *, require_key: bool = True) -> dict[str, str]:
        api_key = resolve_api_key(config.api_key, env_var="OPENAI_API_KEY" if require_key else None)
        if require_key and not api_key:
            raise ProviderAuthError("OpenAI provider requires an API key.")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _resolve_base_url(self, config: LLMConfig) -> str:
        return (config.base_url or self._default_base_url).rstrip("/")

    async def generate(
        self,
        messages: list[LLMMessage],
        config: LLMConfig,
    ) -> LLMResponse:
        base_url = self._resolve_base_url(config)
        headers = self._build_headers(config, require_key=True)
        timeout = config.timeout_seconds or self._default_timeout

        payload: dict[str, Any] = {
            "model": config.model,
            "messages": [{"role": m.role.value, "content": m.content} for m in messages],
            "temperature": config.temperature,
        }
        if config.max_tokens is not None:
            payload["max_tokens"] = config.max_tokens

        data, latency_ms = await send_llm_request(
            "POST",
            f"{base_url}/chat/completions",
            provider_name="OpenAI",
            timeout_seconds=timeout,
            headers=headers,
            json_payload=payload,
        )

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderError("OpenAI response contained no choices.")

        first = choices[0]
        message = first.get("message") or {}
        content = str(message.get("content") or "")
        usage_raw = data.get("usage") or {}

        return LLMResponse(
            content=content,
            model=str(data.get("model") or config.model),
            provider=self.provider_type,
            finish_reason=first.get("finish_reason"),
            usage=LLMUsage(
                prompt_tokens=usage_raw.get("prompt_tokens"),
                completion_tokens=usage_raw.get("completion_tokens"),
                total_tokens=usage_raw.get("total_tokens"),
            ),
            latency_ms=latency_ms,
        )

    async def list_models(self, config: LLMConfig) -> list[str]:
        base_url = self._resolve_base_url(config)
        headers = self._build_headers(config, require_key=True)
        timeout = config.timeout_seconds or self._default_timeout

        data, _ = await send_llm_request(
            "GET",
            f"{base_url}/models",
            provider_name="OpenAI",
            timeout_seconds=timeout,
            headers=headers,
        )
        items = data.get("data") or []
        return sorted(str(item["id"]) for item in items if isinstance(item, dict) and "id" in item)

    async def test_connection(self, config: LLMConfig) -> ProviderConnectionResult:
        base_url = self._resolve_base_url(config)
        headers = self._build_headers(config, require_key=True)
        timeout = config.timeout_seconds or self._default_timeout

        data, latency_ms = await send_llm_request(
            "GET",
            f"{base_url}/models",
            provider_name="OpenAI",
            timeout_seconds=timeout,
            headers=headers,
        )
        models = [
            str(item["id"])
            for item in (data.get("data") or [])
            if isinstance(item, dict) and "id" in item
        ]
        return ProviderConnectionResult(
            ok=True,
            provider=self.provider_type,
            model=config.model,
            latency_ms=latency_ms,
            message=f"Connected successfully ({len(models)} models visible).",
        )
