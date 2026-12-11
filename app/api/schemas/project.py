"""Separate Request and Response Pydantic schemas for Projects."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from app.domain.entities.project import (
    ChunkingConfig,
    ChunkingStrategyType,
    EmbeddingConfig,
    Project,
)


class ProjectCreateRequest(BaseModel):
    """Payload to create a Project with immutable chunking & embedding settings."""

    name: str = Field(min_length=1, max_length=120, examples=["Contratos 2026"])
    description: str | None = Field(
        default=None,
        max_length=1000,
        examples=["Base de contratos comerciais e aditivos."],
    )
    chunking_strategy: ChunkingStrategyType = Field(
        default=ChunkingStrategyType.RECURSIVE,
        description="Fixed chunking strategy used for every document in this project.",
    )
    chunking_config: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding_config: EmbeddingConfig = Field(default_factory=EmbeddingConfig)


class ProjectResponse(BaseModel):
    """Serialized Project returned by the API."""

    id: str
    name: str
    description: str | None
    chunking_strategy: ChunkingStrategyType
    chunking_config: ChunkingConfig
    embedding_config: EmbeddingConfig
    collection_name: str
    document_count: int
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_entity(cls, entity: Project) -> ProjectResponse:
        return cls(
            id=entity.id,
            name=entity.name,
            description=entity.description,
            chunking_strategy=entity.chunking_strategy,
            chunking_config=entity.chunking_config,
            embedding_config=entity.embedding_config,
            collection_name=entity.collection_name,
            document_count=entity.document_count,
            created_at=entity.created_at,
            updated_at=entity.updated_at,
        )


class ProjectListResponse(BaseModel):
    items: list[ProjectResponse]
    total: int
