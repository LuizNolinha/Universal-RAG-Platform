"""Chunk and retrieved chunk domain entities with full provenance metadata."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, Field


class ChunkMetadata(BaseModel):
    """Traceability metadata persisted alongside every vector."""

    document_id: str
    project_id: str
    chunk_id: str
    filename: str
    file_type: str
    chunk_index: int = Field(ge=0)
    page: int | None = None
    location: str | None = None
    chunking_strategy: str
    embedding_model: str
    processed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class Chunk(BaseModel):
    """Text segment ready for embedding and vector persistence."""

    id: str
    content: str
    metadata: ChunkMetadata


class RetrievedChunk(BaseModel):
    """Chunk returned by a vector similarity search with normalized relevance score."""

    chunk: Chunk
    relevance_score: float = Field(ge=0.0, le=1.0)
