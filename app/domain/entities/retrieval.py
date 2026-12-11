"""Retrieval domain entities: query, metadata filters, and search results."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.domain.entities.chunk import RetrievedChunk


class SearchFilter(BaseModel):
    """Structured metadata filter applied during vector retrieval."""

    document_id: str | None = None
    filename: str | None = None
    file_type: str | None = None
    page: int | None = Field(default=None, ge=1)
    extra: dict[str, str | int | float | bool] = Field(default_factory=dict)

    def to_vector_filters(self) -> dict[str, Any]:
        """Convert structured fields + extra pairs into a flat VectorStore filter dict."""
        result: dict[str, Any] = dict(self.extra)
        if self.document_id is not None:
            result["document_id"] = self.document_id
        if self.filename is not None:
            result["filename"] = self.filename
        if self.file_type is not None:
            ext = self.file_type.strip().lower()
            if ext and not ext.startswith("."):
                ext = f".{ext}"
            result["file_type"] = ext
        if self.page is not None:
            result["page"] = self.page
        return result


class SearchQuery(BaseModel):
    """Domain query targeting a specific Project's vector collection without any LLM."""

    project_id: str = Field(min_length=1)
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=100)
    score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    filters: SearchFilter | None = None
    include_scores: bool = True


class SearchResult(BaseModel):
    """Ranked semantic search output with provenance and timing telemetry."""

    project_id: str
    project_name: str
    query: str
    embedding_model: str
    results: list[RetrievedChunk] = Field(default_factory=list)
    total_found: int = 0
    search_time_ms: float = 0.0
