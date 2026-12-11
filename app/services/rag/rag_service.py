"""RAGEngine orchestrating RetrievalService, PromptBuilder, LLM Gateway, and CitationValidator."""

from __future__ import annotations

import time

from app.core.logging import get_logger
from app.domain.entities.llm import LLMUsage
from app.domain.entities.rag import RAGMetadata, RAGQuery, RAGResult
from app.domain.entities.retrieval import SearchQuery
from app.infrastructure.llm_providers.factory import LLMProviderFactory
from app.services.rag.citation_validator import CitationValidator
from app.services.rag.prompt_builder import PromptBuilder
from app.services.retrieval.retrieval_service import RetrievalService

logger = get_logger(__name__)

_NO_CONTEXT_ANSWER = (
    "Não encontrei informações suficientes nos documentos deste projeto "
    "para responder a essa pergunta."
)


class RAGEngine:
    """Provider-agnostic RAG orchestrator with grounding and deterministic citations."""

    def __init__(
        self,
        *,
        retrieval_service: RetrievalService,
        llm_factory: LLMProviderFactory,
        prompt_builder: PromptBuilder | None = None,
        citation_validator: CitationValidator | None = None,
    ) -> None:
        self._retrieval_service = retrieval_service
        self._llm_factory = llm_factory
        self._prompt_builder = prompt_builder or PromptBuilder()
        self._citation_validator = citation_validator or CitationValidator()

    async def query(
        self,
        request: RAGQuery,
        *,
        embedding_api_key: str | None = None,
    ) -> RAGResult:
        """Execute full grounded RAG pipeline scoped to the requested Project."""
        started = time.perf_counter()

        search_result = await self._retrieval_service.retrieve(
            SearchQuery(
                project_id=request.project_id,
                query=request.question,
                top_k=request.top_k,
                score_threshold=request.score_threshold,
                filters=request.filters,
                include_scores=True,
            ),
            embedding_api_key=embedding_api_key,
        )

        # Safe short-circuit: never call an LLM when zero relevant chunks were retrieved.
        if not search_result.results:
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.info(
                "rag_short_circuit_no_context",
                project_id=search_result.project_id,
                provider=request.llm_config.provider.value,
                model=request.llm_config.model,
            )
            return RAGResult(
                answer=_NO_CONTEXT_ANSWER,
                citations=[],
                metadata=RAGMetadata(
                    project_id=search_result.project_id,
                    project_name=search_result.project_name,
                    model=request.llm_config.model,
                    provider=request.llm_config.provider,
                    embedding_model=search_result.embedding_model,
                    retrieved_chunks=0,
                    cited_chunks=0,
                    sufficient_context=False,
                    citation_mode="none",
                    latency_ms=elapsed_ms,
                    usage=LLMUsage(),
                ),
            )

        built_prompt = self._prompt_builder.build(
            question=request.question,
            retrieved_chunks=search_result.results,
            max_context_chars=request.max_context_chars,
        )

        llm_provider = self._llm_factory.get_provider(request.llm_config.provider)
        llm_response = await llm_provider.generate(
            built_prompt.messages,
            request.llm_config,
        )

        validated = self._citation_validator.validate(
            raw_answer=llm_response.content,
            source_map=built_prompt.source_map,
        )

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.info(
            "rag_query_completed",
            project_id=search_result.project_id,
            provider=llm_response.provider.value,
            model=llm_response.model,
            retrieved_chunks=len(search_result.results),
            cited_chunks=len(validated.citations),
            citation_mode=validated.citation_mode,
            latency_ms=elapsed_ms,
        )

        return RAGResult(
            answer=validated.cleaned_answer,
            citations=validated.citations,
            metadata=RAGMetadata(
                project_id=search_result.project_id,
                project_name=search_result.project_name,
                model=llm_response.model,
                provider=llm_response.provider,
                embedding_model=search_result.embedding_model,
                retrieved_chunks=len(search_result.results),
                cited_chunks=len(validated.citations),
                sufficient_context=validated.sufficient_context,
                citation_mode=validated.citation_mode,
                latency_ms=elapsed_ms,
                usage=llm_response.usage,
            ),
        )
