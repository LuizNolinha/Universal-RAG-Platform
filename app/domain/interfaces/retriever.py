"""Domain port interfaces for Retrieval, Reranking, and future Hybrid Lexical Search."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from app.domain.entities.chunk import RetrievedChunk
from app.domain.entities.retrieval import SearchQuery, SearchResult


@runtime_checkable
class Retriever(Protocol):
    """Contract for any retrieval engine (pure vector, hybrid, etc.)."""

    async def retrieve(
        self,
        query: SearchQuery,
        *,
        embedding_api_key: str | None = None,
    ) -> SearchResult: ...


@runtime_checkable
class Reranker(Protocol):
    """Extension port for cross-encoder or model-based post-retrieval reranking."""

    async def rerank(
        self,
        query_text: str,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]: ...


@runtime_checkable
class LexicalIndex(Protocol):
    """Extension port for lexical retrieval (e.g., BM25) to power Hybrid Search."""

    async def search(
        self,
        collection_name: str,
        query_text: str,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]: ...
