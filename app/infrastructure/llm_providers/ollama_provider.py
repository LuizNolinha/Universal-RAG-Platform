"""Ollama local LLM provider adapter (/api/chat and /api/tags)."""

from __future__ import annotations

from typing import Any

from app.domain.entities.llm import (
    LLMConfig,
    LLMMessage,
    LLMProviderType,
    LLMResponse,
    LLMUsage,
    ProviderConnectionResult,
    ProviderDescriptor,
)
from app.infrastructure.llm_providers.base import send_llm_request


class OllamaLLMProvider:
    """Adapter for local Ollama instances with zero API key requirement."""

    provider_type: LLMProviderType = LLMProviderType.OLLAMA

    def __init__(
        self,
        *,
        default_base_url: str = "http://localhost:11434",
        default_timeout_seconds: float = 120.0,
    ) -> None:
        self._default_base_url = default_base_url.rstrip("/")
        self._default_timeout = default_timeout_seconds

    def descriptor(self) -> ProviderDescriptor:
        return ProviderDescriptor(
            id=self.provider_type.value,
            name="Ollama (Local)",
            category="llm",
            requires_api_key=False,
            supports_custom_base_url=True,
            supports_model_listing=True,
            default_base_url=self._default_base_url,
        )

    def _resolve_base_url(self, config: LLMConfig) -> str:
        return (config.base_url or self._default_base_url).rstrip("/")

    async def generate(
        self,
        messages: list[LLMMessage],
        config: LLMConfig,
    ) -> LLMResponse:
        base_url = self._resolve_base_url(config)
        timeout = config.timeout_seconds or self._default_timeout

        options: dict[str, Any] = {"temperature": config.temperature}
        if config.max_tokens is not None:
            options["num_predict"] = config.max_tokens

        payload: dict[str, Any] = {
            "model": config.model,
            "messages": [{"role": m.role.value, "content": m.content} for m in messages],
            "stream": False,
            "options": options,
        }

        data, latency_ms = await send_llm_request(
            "POST",
            f"{base_url}/api/chat",
            provider_name="Ollama",
            timeout_seconds=timeout,
            json_payload=payload,
        )

        msg = data.get("message") or {}
        content = str(msg.get("content") or "")
        prompt_tok = data.get("prompt_eval_count")
        comp_tok = data.get("eval_count")
        total_tok = (
            (prompt_tok + comp_tok)
            if (prompt_tok is not None and comp_tok is not None)
            else None
        )

        return LLMResponse(
            content=content,
            model=str(data.get("model") or config.model),
            provider=self.provider_type,
            finish_reason=data.get("done_reason"),
            usage=LLMUsage(
                prompt_tokens=prompt_tok,
                completion_tokens=comp_tok,
                total_tokens=total_tok,
            ),
            latency_ms=latency_ms,
        )

    async def list_models(self, config: LLMConfig) -> list[str]:
        base_url = self._resolve_base_url(config)
        timeout = config.timeout_seconds or self._default_timeout

        data, _ = await send_llm_request(
            "GET",
            f"{base_url}/api/tags",
            provider_name="Ollama",
            timeout_seconds=timeout,
        )
        models = data.get("models") or []
        return sorted(
            str(item["name"]) for item in models if isinstance(item, dict) and "name" in item
        )

    async def test_connection(self, config: LLMConfig) -> ProviderConnectionResult:
        base_url = self._resolve_base_url(config)
        timeout = config.timeout_seconds or self._default_timeout

        data, latency_ms = await send_llm_request(
            "GET",
            f"{base_url}/api/tags",
            provider_name="Ollama",
            timeout_seconds=timeout,
        )
        models = [
            str(item["name"])
            for item in (data.get("models") or [])
            if isinstance(item, dict) and "name" in item
        ]
        model_note = ""
        if config.model and config.model != "default":
            is_pulled = any(
                m == config.model or m.startswith(f"{config.model}:") for m in models
            )
            model_note = (
                f" Model '{config.model}' is available."
                if is_pulled
                else f" Model '{config.model}' not pulled locally yet."
            )

        return ProviderConnectionResult(
            ok=True,
            provider=self.provider_type,
            model=config.model,
            latency_ms=latency_ms,
            message=f"Connected to Ollama ({len(models)} local models).{model_note}",
        )
