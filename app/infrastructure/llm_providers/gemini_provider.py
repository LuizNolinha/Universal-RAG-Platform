"""Google Gemini API LLM provider adapter using x-goog-api-key header."""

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


class GeminiLLMProvider:
    """Adapter for Google Gemini generateContent API (API key strictly in header)."""

    provider_type: LLMProviderType = LLMProviderType.GEMINI

    def __init__(
        self,
        *,
        default_base_url: str = "https://generativelanguage.googleapis.com",
        default_timeout_seconds: float = 60.0,
    ) -> None:
        self._default_base_url = default_base_url.rstrip("/")
        self._default_timeout = default_timeout_seconds

    def descriptor(self) -> ProviderDescriptor:
        return ProviderDescriptor(
            id=self.provider_type.value,
            name="Google Gemini",
            category="llm",
            requires_api_key=True,
            supports_custom_base_url=True,
            supports_model_listing=True,
            default_base_url=self._default_base_url,
        )

    def _build_headers(self, config: LLMConfig) -> dict[str, str]:
        api_key = resolve_api_key(config.api_key, env_var="GEMINI_API_KEY")
        if not api_key:
            raise ProviderAuthError("Google Gemini provider requires an API key.")
        return {
            "x-goog-api-key": api_key,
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
        contents = [
            {
                "role": "model" if m.role == LLMRole.ASSISTANT else "user",
                "parts": [{"text": m.content}],
            }
            for m in messages
            if m.role != LLMRole.SYSTEM
        ]
        if not contents:
            raise ProviderError("Google Gemini requires at least one user message.")

        generation_config: dict[str, Any] = {"temperature": config.temperature}
        if config.max_tokens is not None:
            generation_config["maxOutputTokens"] = config.max_tokens

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_parts:
            payload["system_instruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

        model_id = config.model.removeprefix("models/")
        url = f"{base_url}/v1beta/models/{model_id}:generateContent"

        data, latency_ms = await send_llm_request(
            "POST",
            url,
            provider_name="Gemini",
            timeout_seconds=timeout,
            headers=headers,
            json_payload=payload,
        )

        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ProviderError("Gemini response contained no candidates.")

        first = candidates[0]
        parts = (first.get("content") or {}).get("parts") or []
        visible_parts = [
            str(part.get("text", ""))
            for part in parts
            if isinstance(part, dict) and part.get("text") and not part.get("thought")
        ]
        text = "\n".join(visible_parts).strip()

        finish_reason = first.get("finishReason")
        if not text:
            if finish_reason == "MAX_TOKENS":
                raise ProviderError(
                    f"Gemini model '{model_id}' hit max_tokens ({config.max_tokens}) "
                    "before producing visible answer text. Thinking models share max_tokens "
                    "with internal reasoning — increase max_tokens (e.g., 4096 or 8192)."
                )
            raise ProviderError(
                f"Gemini model '{model_id}' returned an empty response "
                f"(finishReason={finish_reason or 'UNKNOWN'})."
            )

        usage_raw = data.get("usageMetadata") or {}
        return LLMResponse(
            content=text,
            model=model_id,
            provider=self.provider_type,
            finish_reason=finish_reason,
            usage=LLMUsage(
                prompt_tokens=usage_raw.get("promptTokenCount"),
                completion_tokens=usage_raw.get("candidatesTokenCount"),
                total_tokens=usage_raw.get("totalTokenCount"),
            ),
            latency_ms=latency_ms,
        )

    async def list_models(self, config: LLMConfig) -> list[str]:
        base_url = self._resolve_base_url(config)
        headers = self._build_headers(config)
        timeout = config.timeout_seconds or self._default_timeout

        data, _ = await send_llm_request(
            "GET",
            f"{base_url}/v1beta/models",
            provider_name="Gemini",
            timeout_seconds=timeout,
            headers=headers,
        )
        items = data.get("models") or []
        return sorted(
            str(item["name"]).removeprefix("models/")
            for item in items
            if isinstance(item, dict) and "name" in item
        )

    async def test_connection(self, config: LLMConfig) -> ProviderConnectionResult:
        base_url = self._resolve_base_url(config)
        headers = self._build_headers(config)
        timeout = config.timeout_seconds or self._default_timeout

        data, latency_ms = await send_llm_request(
            "GET",
            f"{base_url}/v1beta/models",
            provider_name="Gemini",
            timeout_seconds=timeout,
            headers=headers,
        )
        models = [
            str(item["name"]).removeprefix("models/")
            for item in (data.get("models") or [])
            if isinstance(item, dict) and "name" in item
        ]
        return ProviderConnectionResult(
            ok=True,
            provider=self.provider_type,
            model=config.model,
            latency_ms=latency_ms,
            message=f"Connected to Google Gemini ({len(models)} models visible).",
        )
