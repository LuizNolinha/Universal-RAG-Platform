"""Separate Pydantic Request and Response schemas for grounded RAG queries."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, SecretStr

from app.api.schemas.search import SearchMetadataFilterSchema
from app.domain.entities.llm import LLMConfig, LLMProviderType, LLMUsage
from app.domain.entities.rag import Citation, RAGMetadata, RAGQuery, RAGResult


class RAGLLMConfigRequest(BaseModel):
    """Per-request LLM provider & generation parameters (API key protected by SecretStr)."""

    provider: LLMProviderType = Field(examples=["openai"])
    model: str = Field(min_length=1, max_length=200, examples=["gpt-4o-mini"])
    api_key: SecretStr | None = None
    base_url: str | None = Field(default=None, max_length=500)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    timeout_seconds: float | None = Field(default=None, gt=0.0, le=300.0)

    def to_domain(self, *, header_api_key: str | None = None) -> LLMConfig:
        resolved_key = self.api_key
        if resolved_key is None and header_api_key:
            resolved_key = SecretStr(header_api_key)
        return LLMConfig(
            provider=self.provider,
            model=self.model,
            api_key=resolved_key,
            base_url=self.base_url,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            timeout_seconds=self.timeout_seconds,
        )


class RAGQueryRequest(BaseModel):
    """Payload for grounded Retrieval-Augmented Generation over a selected Project."""

    project_id: str = Field(
        min_length=1,
        description="Target Project ID whose documents will be searched.",
        examples=["proj_a1b2c3d4e5f6"],
    )
    question: str = Field(
        min_length=1,
        max_length=4000,
        description="User question to answer strictly from the project's documents.",
        examples=["Qual é o prazo de pagamento estabelecido no contrato?"],
    )
    top_k: int = Field(default=5, ge=1, le=50)
    score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    filters: SearchMetadataFilterSchema | None = None
    llm: RAGLLMConfigRequest
    max_context_chars: int = Field(default=16000, ge=500, le=120000)

    def to_domain(self, *, header_provider_api_key: str | None = None) -> RAGQuery:
        return RAGQuery(
            project_id=self.project_id,
            question=self.question,
            top_k=self.top_k,
            score_threshold=self.score_threshold,
            filters=self.filters.to_domain() if self.filters else None,
            llm_config=self.llm.to_domain(header_api_key=header_provider_api_key),
            max_context_chars=self.max_context_chars,
        )


class CitationResponse(BaseModel):
    """Application-validated citation traceable to the original document and chunk."""

    source_id: str
    document_id: str
    filename: str
    chunk_id: str
    page: int | None
    location: str | None
    content: str
    relevance_score: float

    @classmethod
    def from_entity(cls, entity: Citation) -> CitationResponse:
        return cls(**entity.model_dump())


class RAGMetadataResponse(BaseModel):
    project_id: str
    project_name: str
    model: str
    provider: LLMProviderType
    embedding_model: str
    retrieved_chunks: int
    cited_chunks: int
    sufficient_context: bool
    citation_mode: Literal["explicit", "retrieved_fallback", "none"]
    latency_ms: float
    usage: LLMUsage

    @classmethod
    def from_entity(cls, entity: RAGMetadata) -> RAGMetadataResponse:
        return cls(**entity.model_dump())


class RAGQueryResponse(BaseModel):
    """Structured RAG response containing grounded answer, verified citations, and telemetry."""

    answer: str
    citations: list[CitationResponse]
    metadata: RAGMetadataResponse

    @classmethod
    def from_entity(cls, entity: RAGResult) -> RAGQueryResponse:
        return cls(
            answer=entity.answer,
            citations=[CitationResponse.from_entity(c) for c in entity.citations],
            metadata=RAGMetadataResponse.from_entity(entity.metadata),
        )
