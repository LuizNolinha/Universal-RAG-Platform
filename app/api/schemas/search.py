"""Separate Pydantic Request and Response schemas for LLM-free semantic search."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from app.domain.entities.chunk import RetrievedChunk
from app.domain.entities.retrieval import SearchFilter, SearchQuery, SearchResult


class SearchMetadataFilterSchema(BaseModel):
    """Optional metadata filters narrowing semantic search results."""

    document_id: str | None = Field(default=None, examples=["doc_a1b2c3d4e5f6"])
    filename: str | None = Field(default=None, examples=["contrato.pdf"])
    file_type: str | None = Field(default=None, examples=[".pdf"])
    page: int | None = Field(default=None, ge=1, examples=[4])
    extra: dict[str, str | int | float | bool] = Field(default_factory=dict)

    def to_domain(self) -> SearchFilter:
        return SearchFilter(
            document_id=self.document_id,
            filename=self.filename,
            file_type=self.file_type,
            page=self.page,
            extra=self.extra,
        )


class SearchRequest(BaseModel):
    """Semantic similarity search request scoped to a Project (no LLM involved)."""

    project_id: str = Field(
        min_length=1,
        description="Target Project ID to search.",
        examples=["proj_a1b2c3d4e5f6"],
    )
    query: str = Field(
        min_length=1,
        max_length=4000,
        description="Natural language query text.",
        examples=["Qual é o prazo de pagamento do contrato?"],
    )
    top_k: int = Field(default=5, ge=1, le=100, description="Maximum chunks to return.")
    score_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Minimum normalized cosine similarity score in [0.0, 1.0].",
    )
    filters: SearchMetadataFilterSchema | None = None
    include_scores: bool = Field(
        default=True,
        description="Include normalized relevance scores in returned items.",
    )

    def to_domain(self) -> SearchQuery:
        return SearchQuery(
            project_id=self.project_id,
            query=self.query,
            top_k=self.top_k,
            score_threshold=self.score_threshold,
            filters=self.filters.to_domain() if self.filters else None,
            include_scores=self.include_scores,
        )


class HybridSearchRequest(SearchRequest):
    """Contract for future Hybrid Search combining dense vector + lexical BM25 rankings."""

    vector_weight: float = Field(default=0.7, ge=0.0, le=1.0)
    lexical_weight: float = Field(default=0.3, ge=0.0, le=1.0)


class SearchResultItemResponse(BaseModel):
    """Single retrieved chunk with full provenance metadata and optional relevance score."""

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
    relevance_score: float | None = None

    @classmethod
    def from_entity(
        cls, item: RetrievedChunk, *, include_scores: bool = True
    ) -> SearchResultItemResponse:
        meta = item.chunk.metadata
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
            content=item.chunk.content,
            relevance_score=item.relevance_score if include_scores else None,
        )


class SearchResponse(BaseModel):
    """Direct vector search response returned without invoking any LLM."""

    project_id: str
    project_name: str
    query: str
    embedding_model: str
    total: int
    search_time_ms: float
    results: list[SearchResultItemResponse]

    @classmethod
    def from_entity(cls, entity: SearchResult, *, include_scores: bool = True) -> SearchResponse:
        return cls(
            project_id=entity.project_id,
            project_name=entity.project_name,
            query=entity.query,
            embedding_model=entity.embedding_model,
            total=entity.total_found,
            search_time_ms=entity.search_time_ms,
            results=[
                SearchResultItemResponse.from_entity(item, include_scores=include_scores)
                for item in entity.results
            ],
        )
