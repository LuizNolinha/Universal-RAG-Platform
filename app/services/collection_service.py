"""Application use cases for low-level Vector Store collection management."""

from __future__ import annotations

import re
from typing import Any

from app.core.exceptions import DomainValidationError, ResourceNotFoundError
from app.domain.entities.collection import CollectionInfo
from app.domain.interfaces.vector_store import VectorStore

_COLLECTION_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,61}[a-zA-Z0-9]$")


class CollectionService:
    """Manages Vector Store collections directly for infrastructure consumers."""

    def __init__(self, vector_store: VectorStore) -> None:
        self._vector_store = vector_store

    async def create_collection(
        self, *, name: str, metadata: dict[str, Any] | None = None
    ) -> CollectionInfo:
        if not _COLLECTION_NAME_RE.match(name):
            raise DomainValidationError(
                "Collection name must be 3-63 characters, start/end with alphanumeric, "
                "and contain only letters, digits, '.', '_', or '-'."
            )
        return await self._vector_store.create_collection(name, metadata=metadata)

    async def list_collections(self) -> list[CollectionInfo]:
        return await self._vector_store.list_collections()

    async def get_collection(self, collection_id: str) -> CollectionInfo:
        info = await self._vector_store.get_collection(collection_id)
        if info is None:
            raise ResourceNotFoundError(f"Collection '{collection_id}' not found.")
        return info

    async def delete_collection(self, collection_id: str) -> None:
        await self._vector_store.delete_collection(collection_id)
