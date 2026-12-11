"""Separate Pydantic Response schemas for Documents and Chunks."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel

from app.domain.entities.chunk import Chunk
from app.domain.entities.document import Document, DocumentStatus


class DocumentResponse(BaseModel):
    """Serialized Document record including lifecycle status and provenance."""

    id: str
    project_id: str
    filename: str
    file_type: str
    file_size_bytes: int
    status: DocumentStatus
    error_message: str | None
    chunk_count: int
    metadata: dict[str, Any]
    created_at: datetime
    updated_at: datetime
    processed_at: datetime | None

    @classmethod
    def from_entity(cls, entity: Document) -> DocumentResponse:
        return cls(
            id=entity.id,
            project_id=entity.project_id,
            filename=entity.filename,
            file_type=entity.file_type,
            file_size_bytes=entity.file_size_bytes,
            status=entity.status,
            error_message=entity.error_message,
            chunk_count=entity.chunk_count,
            metadata=entity.metadata,
            created_at=entity.created_at,
            updated_at=entity.updated_at,
            processed_at=entity.processed_at,
        )


class DocumentListResponse(BaseModel):
    items: list[DocumentResponse]
    total: int


class ChunkResponse(BaseModel):
    """Serialized indexed Chunk with full source metadata."""

    chunk_id: str
    document_id: str
    project_id: str
    filename: str
    file_type: str
    chunk_index: int
    page: int | None
    location: str | None
    chunking_strategy: str
    embedding_model: str
    processed_at: datetime
    content: str

    @classmethod
    def from_entity(cls, entity: Chunk) -> ChunkResponse:
        meta = entity.metadata
        return cls(
            chunk_id=meta.chunk_id,
            document_id=meta.document_id,
            project_id=meta.project_id,
            filename=meta.filename,
            file_type=meta.file_type,
            chunk_index=meta.chunk_index,
            page=meta.page,
            location=meta.location,
            chunking_strategy=meta.chunking_strategy,
            embedding_model=meta.embedding_model,
            processed_at=meta.processed_at,
            content=entity.content,
        )


class DocumentChunksResponse(BaseModel):
    document_id: str
    items: list[ChunkResponse]
    total: int
