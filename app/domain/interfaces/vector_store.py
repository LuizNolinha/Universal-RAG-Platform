"""Abstract Vector Store port allowing seamless backend substitution."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from app.domain.entities.chunk import Chunk, RetrievedChunk
from app.domain.entities.collection import CollectionInfo


@runtime_checkable
class VectorStore(Protocol):
    """Contract for vector database adapters (ChromaDB initial implementation)."""

    async def create_collection(
        self, name: str, metadata: dict[str, Any] | None = None
    ) -> CollectionInfo: ...

    async def delete_collection(self, name: str) -> None: ...

    async def list_collections(self) -> list[CollectionInfo]: ...

    async def get_collection(self, name: str) -> CollectionInfo | None: ...

    async def upsert_chunks(
        self,
        collection_name: str,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> None: ...

    async def update_chunks(
        self,
        collection_name: str,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> None: ...

    async def delete_by_document(self, collection_name: str, document_id: str) -> int: ...

    async def delete_by_ids(self, collection_name: str, chunk_ids: list[str]) -> int: ...

    async def get_chunks_by_document(
        self, collection_name: str, document_id: str
    ) -> list[Chunk]: ...

    async def similarity_search(
        self,
        collection_name: str,
        query_embedding: list[float],
        top_k: int = 5,
        score_threshold: float | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]: ...

    async def health_check(self) -> bool: ...
