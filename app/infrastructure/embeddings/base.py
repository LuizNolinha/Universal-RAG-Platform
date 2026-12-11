"""Shared batching, retry/backoff, and embedding dimension validation helpers."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable, Iterator

import httpx

from app.core.exceptions import (
    EmbeddingDimensionMismatchError,
    ProviderAuthError,
    ProviderError,
    ProviderTimeoutError,
)

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


def iter_batches[T](items: list[T], batch_size: int) -> Iterator[list[T]]:
    """Yield slices of at most batch_size items."""
    size = max(1, batch_size)
    for idx in range(0, len(items), size):
        yield items[idx : idx + size]


def validate_embeddings(
    vectors: list[list[float]],
    *,
    expected_count: int,
    expected_dimension: int | None = None,
) -> int:
    """Validate vector count, finiteness, uniformity, and pinned collection dimension."""
    if len(vectors) != expected_count:
        raise ProviderError(
            f"Embedding provider returned {len(vectors)} vectors for {expected_count} inputs."
        )
    if not vectors:
        return expected_dimension or 0

    first_dim = len(vectors[0])
    if first_dim == 0:
        raise ProviderError("Embedding provider returned an empty vector.")

    for idx, vec in enumerate(vectors):
        if len(vec) != first_dim:
            raise EmbeddingDimensionMismatchError(
                f"Inconsistent vector dimension at index {idx}: "
                f"got {len(vec)}, expected {first_dim}."
            )
        if not all(math.isfinite(val) for val in vec):
            raise ProviderError(f"Non-finite float detected in embedding at index {idx}.")

    if expected_dimension is not None and first_dim != expected_dimension:
        raise EmbeddingDimensionMismatchError(
            f"Embedding dimension mismatch: model produced {first_dim}-d vectors, "
            f"but project/collection requires {expected_dimension}-d vectors.",
            details={
                "actual_dimension": first_dim,
                "expected_dimension": expected_dimension,
            },
        )

    return first_dim


async def post_json_with_retry(
    client: httpx.AsyncClient,
    url: str,
    *,
    json_payload: dict[str, object],
    headers: dict[str, str] | None = None,
    provider_name: str,
    max_retries: int = 3,
    base_delay_seconds: float = 0.25,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> httpx.Response:
    """Execute an HTTP POST with timeout mapping and exponential backoff on 429/5xx."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = await client.post(url, json=json_payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"{provider_name} embedding request timed out."
            ) from exc
        except httpx.HTTPError as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                await sleep_fn(base_delay_seconds * (2**attempt))
                continue
            raise ProviderError(
                f"{provider_name} embedding request failed: {exc}"
            ) from exc

        if response.status_code in (401, 403):
            raise ProviderAuthError(
                f"{provider_name} rejected authentication credentials "
                f"(HTTP {response.status_code})."
            )

        if response.status_code in _RETRYABLE_STATUS_CODES and attempt + 1 < max_retries:
            await sleep_fn(base_delay_seconds * (2**attempt))
            continue

        if response.status_code >= 400:
            raise ProviderError(
                f"{provider_name} embedding request returned HTTP {response.status_code}.",
                details={"status_code": response.status_code},
            )

        return response

    raise ProviderError(f"{provider_name} embedding request failed after retries: {last_exc}")
