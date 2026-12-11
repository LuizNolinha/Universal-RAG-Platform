"""Shared HTTP helper and error/secret handling for LLM provider adapters."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx
from pydantic import SecretStr

from app.core.exceptions import (
    ProviderAuthError,
    ProviderError,
    ProviderTimeoutError,
)


def resolve_api_key(secret: SecretStr | None, env_var: str | None = None) -> str | None:
    """Extract raw API key only at the HTTP boundary, falling back to an env var if allowed."""
    if secret is not None:
        raw = secret.get_secret_value().strip()
        if raw:
            return raw
    if env_var:
        from_env = os.getenv(env_var, "").strip()
        if from_env:
            return from_env
    return None


async def send_llm_request(
    method: str,
    url: str,
    *,
    provider_name: str,
    timeout_seconds: float,
    headers: dict[str, str] | None = None,
    json_payload: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], float]:
    """Execute an async HTTP call to an LLM provider with uniform timeout & error mapping."""
    started = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            response = await client.request(
                method,
                url,
                headers=headers,
                json=json_payload,
            )
    except httpx.TimeoutException as exc:
        raise ProviderTimeoutError(
            f"{provider_name} request timed out after {timeout_seconds}s."
        ) from exc
    except httpx.HTTPError as exc:
        raise ProviderError(f"{provider_name} connection failed: {exc}") from exc

    latency_ms = round((time.perf_counter() - started) * 1000, 2)

    if response.status_code in (401, 403):
        raise ProviderAuthError(
            f"{provider_name} rejected authentication credentials (HTTP {response.status_code})."
        )

    if response.status_code >= 400:
        detail_msg = ""
        try:
            err_body = response.json()
            if isinstance(err_body, dict):
                err_obj = err_body.get("error")
                if isinstance(err_obj, dict) and err_obj.get("message"):
                    detail_msg = f": {err_obj['message']}"
                elif isinstance(err_obj, str):
                    detail_msg = f": {err_obj}"
        except Exception:
            pass
        raise ProviderError(
            f"{provider_name} returned HTTP {response.status_code}{detail_msg}",
            details={"status_code": response.status_code, "provider": provider_name},
        )

    try:
        data = response.json()
    except ValueError as exc:
        raise ProviderError(f"{provider_name} returned invalid JSON response.") from exc

    if not isinstance(data, dict):
        raise ProviderError(f"{provider_name} returned unexpected payload format.")

    return data, latency_ms
