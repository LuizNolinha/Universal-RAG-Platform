"""Project aggregate and chunking/embedding configuration entities."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field, model_validator


class ChunkingStrategyType(StrEnum):
    """Supported chunking strategies pinned at project creation."""

    FIXED_SIZE = "fixed_size"
    RECURSIVE = "recursive"
    SENTENCE = "sentence"
    SEMANTIC = "semantic"


class LengthUnit(StrEnum):
    """Unit used by Fixed Size chunking."""

    CHARACTERS = "characters"
    TOKENS = "tokens"


class ChunkingConfig(BaseModel):
    """Parameters governing how documents inside a project are split into chunks."""

    chunk_size: int = Field(default=1000, ge=50, le=32000)
    chunk_overlap: int = Field(default=200, ge=0, le=16000)
    min_chunk_size: int = Field(default=50, ge=1, le=16000)
    separators: list[str] = Field(default_factory=lambda: ["\n\n", "\n", ". ", " ", ""])
    length_unit: LengthUnit = LengthUnit.CHARACTERS
    semantic_threshold: float = Field(default=0.75, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_bounds(self) -> ChunkingConfig:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly smaller than chunk_size.")
        if self.min_chunk_size > self.chunk_size:
            raise ValueError("min_chunk_size cannot exceed chunk_size.")
        return self


class EmbeddingProviderType(StrEnum):
    """Supported embedding providers decoupled from LLM providers."""

    OPENAI = "openai"
    OLLAMA = "ollama"
    SENTENCE_TRANSFORMERS = "sentence_transformers"


class EmbeddingConfig(BaseModel):
    """Embedding model configuration pinned per project/collection."""

    provider: EmbeddingProviderType = EmbeddingProviderType.SENTENCE_TRANSFORMERS
    model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        min_length=1,
        max_length=200,
    )
    dimension: int | None = Field(default=None, ge=1, le=16384)
    base_url: str | None = Field(default=None, max_length=500)


class Project(BaseModel):
    """Primary workspace aggregate pinning chunking strategy and embedding space."""

    id: str
    name: str = Field(min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=1000)
    chunking_strategy: ChunkingStrategyType
    chunking_config: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding_config: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    collection_name: str
    document_count: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
