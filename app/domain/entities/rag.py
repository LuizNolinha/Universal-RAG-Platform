"""RAG Engine domain entities: query, verified citations, metadata, and response."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.domain.entities.llm import LLMConfig, LLMProviderType, LLMUsage
from app.domain.entities.retrieval import SearchFilter


class Citation(BaseModel):
    """Verified, application-grounded citation linked directly to a retrieved Chunk."""

    source_id: str
    document_id: str
    filename: str
    chunk_id: str
    page: int | None = None
    location: str | None = None
    content: str
    relevance_score: float = Field(ge=0.0, le=1.0)


class RAGMetadata(BaseModel):
    """Execution telemetry and provenance summary for a RAG query."""

    project_id: str
    project_name: str
    model: str
    provider: LLMProviderType
    embedding_model: str
    retrieved_chunks: int = Field(ge=0)
    cited_chunks: int = Field(ge=0)
    sufficient_context: bool
    citation_mode: Literal["explicit", "retrieved_fallback", "none"]
    latency_ms: float = 0.0
    usage: LLMUsage = Field(default_factory=LLMUsage)


class RAGQuery(BaseModel):
    """Domain request to run grounded Retrieval-Augmented Generation over a Project."""

    project_id: str = Field(min_length=1)
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=50)
    score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    filters: SearchFilter | None = None
    llm_config: LLMConfig
    max_context_chars: int = Field(default=16000, ge=500, le=120000)


class RAGResult(BaseModel):
    """Grounded RAG answer accompanied exclusively by application-verified citations."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    metadata: RAGMetadata
