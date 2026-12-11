"""Anthropic Messages API LLM provider adapter."""

from __future__ import annotations

from typing import Any

from app.core.exceptions import ProviderAuthError, ProviderError
from app.domain.entities.llm import (
    LLMConfig,
    LLMMessage,
    LLMProviderType,
    LLMResponse,
    LLMRole,
    LLMUsage,
    ProviderConnectionResult,
    ProviderDescriptor,
)
from app.infrastructure.llm_providers.base import resolve_api_key, send_llm_request

_ANTHROPIC_VERSION = "2023-06-01"


class AnthropicLLMProvider:
    """Adapter for Anthropic /v1/messages using x-api-key and dedicated system field."""

    provider_type: LLMProviderType = LLMProviderType.ANTHROPIC

    def __init__(
        self,
        *,
        default_base_url: str = "https://api.anthropic.com",
        default_timeout_seconds: float = 60.0,
    ) -> None:
        self._default_base_url = default_base_url.rstrip("/")
        self._default_timeout = default_timeout_seconds

    def descriptor(self) -> ProviderDescriptor:
        return ProviderDescriptor(
            id=self.provider_type.value,
            name="Anthropic (Claude)",
            category="llm",
            requires_api_key=True,
            supports_custom_base_url=True,
            supports_model_listing=True,
            default_base_url=self._default_base_url,
        )

    def _build_headers(self, config: LLMConfig) -> dict[str, str]:
        api_key = resolve_api_key(config.api_key, env_var="ANTHROPIC_API_KEY")
        if not api_key:
            raise ProviderAuthError("Anthropic provider requires an API key.")
        return {
            "x-api-key": api_key,
            "anthropic-version": _ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }

    def _resolve_base_url(self, config: LLMConfig) -> str:
        return (config.base_url or self._default_base_url).rstrip("/")

    async def generate(
        self,
        messages: list[LLMMessage],
        config: LLMConfig,
    ) -> LLMResponse:
        base_url = self._resolve_base_url(config)
        headers = self._build_headers(config)
        timeout = config.timeout_seconds or self._default_timeout

        system_parts = [m.content for m in messages if m.role == LLMRole.SYSTEM]
        chat_messages = [
            {"role": m.role.value, "content": m.content}
            for m in messages
            if m.role != LLMRole.SYSTEM
        ]
        if not chat_messages:
            raise ProviderError("Anthropic requires at least one user/assistant message.")

        # Anthropic Messages API requires max_tokens; use a generous default when unset.
        payload: dict[str, Any] = {
            "model": config.model,
            "max_tokens": config.max_tokens if config.max_tokens is not None else 8192,
            "temperature": config.temperature,
            "messages": chat_messages,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)

        data, latency_ms = await send_llm_request(
            "POST",
            f"{base_url}/v1/messages",
            provider_name="Anthropic",
            timeout_seconds=timeout,
            headers=headers,
            json_payload=payload,
        )

        blocks = data.get("content") or []
        text_parts = [
            str(block.get("text", ""))
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        usage_raw = data.get("usage") or {}
        in_tok = usage_raw.get("input_tokens")
        out_tok = usage_raw.get("output_tokens")
        total_tok = (in_tok + out_tok) if (in_tok is not None and out_tok is not None) else None

        return LLMResponse(
            content="\n".join(part for part in text_parts if part).strip(),
            model=str(data.get("model") or config.model),
            provider=self.provider_type,
            finish_reason=data.get("stop_reason"),
            usage=LLMUsage(
                prompt_tokens=in_tok,
                completion_tokens=out_tok,
                total_tokens=total_tok,
            ),
            latency_ms=latency_ms,
        )

    async def list_models(self, config: LLMConfig) -> list[str]:
        base_url = self._resolve_base_url(config)
        headers = self._build_headers(config)
        timeout = config.timeout_seconds or self._default_timeout

        data, _ = await send_llm_request(
            "GET",
            f"{base_url}/v1/models",
            provider_name="Anthropic",
            timeout_seconds=timeout,
            headers=headers,
        )
        items = data.get("data") or []
        return sorted(str(item["id"]) for item in items if isinstance(item, dict) and "id" in item)

    async def test_connection(self, config: LLMConfig) -> ProviderConnectionResult:
        base_url = self._resolve_base_url(config)
        headers = self._build_headers(config)
        timeout = config.timeout_seconds or self._default_timeout

        data, latency_ms = await send_llm_request(
            "GET",
            f"{base_url}/v1/models",
            provider_name="Anthropic",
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
            message=f"Connected to Anthropic ({len(models)} models visible).",
        )
