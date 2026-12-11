"""Factory resolving the configured ChunkingStrategy for a Project."""

from __future__ import annotations

from app.core.exceptions import DomainValidationError
from app.domain.entities.project import ChunkingStrategyType
from app.domain.interfaces.chunker import ChunkingStrategy
from app.domain.interfaces.embedder import EmbeddingProvider
from app.services.chunking.fixed_size import FixedSizeChunker
from app.services.chunking.recursive import RecursiveChunker
from app.services.chunking.semantic import SemanticChunker
from app.services.chunking.sentence import SentenceChunker


class ChunkerFactory:
    """Resolves independent chunking strategy implementations."""

    def get_chunker(
        self,
        strategy_type: ChunkingStrategyType,
        *,
        embedding_provider: EmbeddingProvider | None = None,
        embedding_api_key: str | None = None,
        embedding_base_url: str | None = None,
    ) -> ChunkingStrategy:
        if strategy_type == ChunkingStrategyType.FIXED_SIZE:
            return FixedSizeChunker()
        if strategy_type == ChunkingStrategyType.RECURSIVE:
            return RecursiveChunker()
        if strategy_type == ChunkingStrategyType.SENTENCE:
            return SentenceChunker()
        if strategy_type == ChunkingStrategyType.SEMANTIC:
            if embedding_provider is None:
                raise DomainValidationError(
                    "Semantic chunking requires an EmbeddingProvider instance."
                )
            return SemanticChunker(
                embedding_provider=embedding_provider,
                api_key=embedding_api_key,
                base_url=embedding_base_url,
            )
        raise DomainValidationError(f"Unsupported chunking strategy: {strategy_type}")
