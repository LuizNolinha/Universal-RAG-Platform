"""Domain port interface for document chunking strategies."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.domain.entities.chunk import Chunk
from app.domain.entities.document import ParsedDocument
from app.domain.entities.project import ChunkingConfig, ChunkingStrategyType


@runtime_checkable
class ChunkingStrategy(Protocol):
    """Contract shared by all independent chunking strategies."""

    strategy_type: ChunkingStrategyType

    async def chunk(
        self,
        document: ParsedDocument,
        config: ChunkingConfig,
        *,
        project_id: str,
        document_id: str,
        embedding_model: str,
    ) -> list[Chunk]: ...
