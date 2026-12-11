"""ChromaDB implementation of the VectorStore domain port."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import chromadb
from chromadb.api import ClientAPI
from chromadb.config import Settings as ChromaClientSettings

from app.core.exceptions import ResourceConflictError, ResourceNotFoundError, VectorStoreError
from app.domain.entities.chunk import Chunk, ChunkMetadata, RetrievedChunk
from app.domain.entities.collection import CollectionInfo

ChromaMetadataValue = str | int | float | bool


def _sanitize_metadata(metadata: dict[str, Any] | None) -> dict[str, ChromaMetadataValue]:
    """Convert arbitrary metadata dicts to Chroma-compatible scalar primitives."""
    sanitized: dict[str, ChromaMetadataValue] = {}
    for key, value in (metadata or {}).items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            sanitized[key] = value
        elif isinstance(value, datetime):
            sanitized[key] = value.astimezone(UTC).isoformat()
        else:
            sanitized[key] = str(value)
    return sanitized


def _build_where_filter(filters: dict[str, Any] | None) -> dict[str, Any] | None:
    """Translate flat key-value filters into ChromaDB `where` syntax."""
    if not filters:
        return None
    cleaned = {k: v for k, v in filters.items() if v is not None}
    if not cleaned:
        return None
    if any(k.startswith("$") for k in cleaned):
        return cleaned
    if len(cleaned) == 1:
        return cleaned
    return {"$and": [{k: v} for k, v in cleaned.items()]}


def _chunk_from_record(chunk_id: str, content: str, raw_meta: dict[str, Any]) -> Chunk:
    processed_raw = raw_meta.get("processed_at")
    processed_at = (
        datetime.fromisoformat(str(processed_raw))
        if processed_raw
        else datetime.now(UTC)
    )
    page_val = raw_meta.get("page")
    page = int(page_val) if page_val is not None else None
    location_val = raw_meta.get("location")
    location = str(location_val) if location_val is not None else None

    metadata = ChunkMetadata(
        document_id=str(raw_meta.get("document_id", "")),
        project_id=str(raw_meta.get("project_id", "")),
        chunk_id=str(raw_meta.get("chunk_id", chunk_id)),
        filename=str(raw_meta.get("filename", "")),
        file_type=str(raw_meta.get("file_type", "")),
        chunk_index=int(raw_meta.get("chunk_index", 0)),
        page=page,
        location=location,
        chunking_strategy=str(raw_meta.get("chunking_strategy", "")),
        embedding_model=str(raw_meta.get("embedding_model", "")),
        processed_at=processed_at,
    )
    return Chunk(id=chunk_id, content=content, metadata=metadata)


class ChromaVectorStore:
    """ChromaDB vector store adapter supporting http, persistent, and ephemeral modes."""

    def __init__(
        self,
        *,
        mode: Literal["http", "persistent", "ephemeral"] = "persistent",
        host: str = "localhost",
        port: int = 8000,
        ssl: bool = False,
        persist_dir: Path | None = None,
    ) -> None:
        self._mode = mode
        self._host = host
        self._port = port
        self._ssl = ssl
        self._persist_dir = persist_dir
        self._client: ClientAPI = self._create_client()

    def _create_client(self) -> ClientAPI:
        chroma_settings = ChromaClientSettings(anonymized_telemetry=False)
        try:
            if self._mode == "http":
                return chromadb.HttpClient(
                    host=self._host,
                    port=self._port,
                    ssl=self._ssl,
                    settings=chroma_settings,
                )
            if self._mode == "persistent":
                target = (self._persist_dir or Path("./data/chroma")).resolve()
                target.mkdir(parents=True, exist_ok=True)
                return chromadb.PersistentClient(
                    path=str(target),
                    settings=chroma_settings,
                )
            return chromadb.EphemeralClient(settings=chroma_settings)
        except Exception as exc:
            raise VectorStoreError(f"Failed to initialize ChromaDB client: {exc}") from exc

    async def create_collection(
        self, name: str, metadata: dict[str, Any] | None = None
    ) -> CollectionInfo:
        def _op() -> CollectionInfo:
            existing = self._get_collection_sync(name)
            if existing is not None:
                raise ResourceConflictError(f"Collection '{name}' already exists.")
            sanitized = _sanitize_metadata(metadata)
            sanitized.setdefault("hnsw:space", "cosine")
            col = self._client.create_collection(name=name, metadata=sanitized)
            return CollectionInfo(
                name=col.name,
                metadata=dict(col.metadata or {}),
                vector_count=col.count(),
            )

        try:
            return await asyncio.to_thread(_op)
        except ResourceConflictError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Failed to create collection '{name}': {exc}") from exc

    async def delete_collection(self, name: str) -> None:
        def _op() -> None:
            if self._get_collection_sync(name) is None:
                raise ResourceNotFoundError(f"Collection '{name}' not found.")
            self._client.delete_collection(name=name)

        try:
            await asyncio.to_thread(_op)
        except ResourceNotFoundError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Failed to delete collection '{name}': {exc}") from exc

    def _get_collection_sync(self, name: str) -> Any | None:
        try:
            return self._client.get_collection(name=name)
        except Exception:
            return None

    async def list_collections(self) -> list[CollectionInfo]:
        def _op() -> list[CollectionInfo]:
            raw_items = self._client.list_collections()
            infos: list[CollectionInfo] = []
            for item in raw_items:
                col_name = item if isinstance(item, str) else item.name
                col = self._client.get_collection(name=col_name)
                infos.append(
                    CollectionInfo(
                        name=col.name,
                        metadata=dict(col.metadata or {}),
                        vector_count=col.count(),
                    )
                )
            return infos

        try:
            return await asyncio.to_thread(_op)
        except Exception as exc:
            raise VectorStoreError(f"Failed to list collections: {exc}") from exc

    async def get_collection(self, name: str) -> CollectionInfo | None:
        def _op() -> CollectionInfo | None:
            col = self._get_collection_sync(name)
            if col is None:
                return None
            return CollectionInfo(
                name=col.name,
                metadata=dict(col.metadata or {}),
                vector_count=col.count(),
            )

        try:
            return await asyncio.to_thread(_op)
        except Exception as exc:
            raise VectorStoreError(f"Failed to inspect collection '{name}': {exc}") from exc

    async def upsert_chunks(
        self,
        collection_name: str,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Chunks and embeddings lists must have equal length.")

        def _op() -> None:
            col = self._get_collection_sync(collection_name)
            if col is None:
                raise ResourceNotFoundError(f"Collection '{collection_name}' not found.")
            col.upsert(
                ids=[c.id for c in chunks],
                documents=[c.content for c in chunks],
                embeddings=embeddings,
                metadatas=[_sanitize_metadata(c.metadata.model_dump()) for c in chunks],
            )

        try:
            await asyncio.to_thread(_op)
        except ResourceNotFoundError:
            raise
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to upsert chunks into '{collection_name}': {exc}"
            ) from exc

    async def update_chunks(
        self,
        collection_name: str,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> None:
        await self.upsert_chunks(collection_name, chunks, embeddings)

    async def delete_by_document(self, collection_name: str, document_id: str) -> int:
        def _op() -> int:
            col = self._get_collection_sync(collection_name)
            if col is None:
                return 0
            existing = col.get(where={"document_id": document_id}, include=[])
            ids: list[str] = list(existing.get("ids") or [])
            if not ids:
                return 0
            col.delete(ids=ids)
            return len(ids)

        try:
            return await asyncio.to_thread(_op)
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to delete vectors for document '{document_id}': {exc}"
            ) from exc

    async def delete_by_ids(self, collection_name: str, chunk_ids: list[str]) -> int:
        if not chunk_ids:
            return 0

        def _op() -> int:
            col = self._get_collection_sync(collection_name)
            if col is None:
                raise ResourceNotFoundError(f"Collection '{collection_name}' not found.")
            col.delete(ids=chunk_ids)
            return len(chunk_ids)

        try:
            return await asyncio.to_thread(_op)
        except ResourceNotFoundError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Failed to delete chunk IDs: {exc}") from exc

    async def get_chunks_by_document(
        self, collection_name: str, document_id: str
    ) -> list[Chunk]:
        def _op() -> list[Chunk]:
            col = self._get_collection_sync(collection_name)
            if col is None:
                raise ResourceNotFoundError(f"Collection '{collection_name}' not found.")
            raw = col.get(
                where={"document_id": document_id},
                include=["documents", "metadatas"],
            )
            ids: list[str] = list(raw.get("ids") or [])
            docs: list[str] = list(raw.get("documents") or [])
            metas: list[dict[str, Any]] = list(raw.get("metadatas") or [])
            chunks = [
                _chunk_from_record(cid, doc, meta or {})
                for cid, doc, meta in zip(ids, docs, metas, strict=False)
            ]
            chunks.sort(key=lambda item: item.metadata.chunk_index)
            return chunks

        try:
            return await asyncio.to_thread(_op)
        except ResourceNotFoundError:
            raise
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to fetch chunks for document '{document_id}': {exc}"
            ) from exc

    async def similarity_search(
        self,
        collection_name: str,
        query_embedding: list[float],
        top_k: int = 5,
        score_threshold: float | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        def _op() -> list[RetrievedChunk]:
            col = self._get_collection_sync(collection_name)
            if col is None:
                raise ResourceNotFoundError(f"Collection '{collection_name}' not found.")
            total = col.count()
            if total == 0:
                return []

            n_results = min(max(1, top_k), total)
            where = _build_where_filter(filters)
            query_kwargs: dict[str, Any] = {
                "query_embeddings": [query_embedding],
                "n_results": n_results,
                "include": ["documents", "metadatas", "distances"],
            }
            if where is not None:
                query_kwargs["where"] = where

            raw = col.query(**query_kwargs)
            ids_nested = raw.get("ids") or [[]]
            docs_nested = raw.get("documents") or [[]]
            metas_nested = raw.get("metadatas") or [[]]
            dists_nested = raw.get("distances") or [[]]

            ids: list[str] = list(ids_nested[0] if ids_nested else [])
            docs: list[str] = list(docs_nested[0] if docs_nested else [])
            metas: list[dict[str, Any]] = list(metas_nested[0] if metas_nested else [])
            dists: list[float] = list(dists_nested[0] if dists_nested else [])

            results: list[RetrievedChunk] = []
            for cid, doc, meta, dist in zip(ids, docs, metas, dists, strict=False):
                # Chroma cosine distance lies in [0, 2]; map to similarity in [0, 1].
                score = round(max(0.0, min(1.0, 1.0 - float(dist))), 6)
                if score_threshold is not None and score < score_threshold:
                    continue
                chunk = _chunk_from_record(cid, doc, meta or {})
                results.append(RetrievedChunk(chunk=chunk, relevance_score=score))

            results.sort(key=lambda item: item.relevance_score, reverse=True)
            return results

        try:
            return await asyncio.to_thread(_op)
        except ResourceNotFoundError:
            raise
        except Exception as exc:
            raise VectorStoreError(
                f"Similarity search failed in '{collection_name}': {exc}"
            ) from exc

    async def health_check(self) -> bool:
        def _op() -> bool:
            self._client.heartbeat()
            return True

        try:
            return await asyncio.to_thread(_op)
        except Exception:
            return False
