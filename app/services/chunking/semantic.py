"""Semantic chunking strategy splitting on cosine similarity drops between sentences."""

from __future__ import annotations

from app.domain.entities.chunk import Chunk
from app.domain.entities.document import ParsedDocument
from app.domain.entities.project import ChunkingConfig, ChunkingStrategyType
from app.domain.interfaces.embedder import EmbeddingProvider
from app.services.chunking.base import (
    RawChunkSegment,
    apply_min_chunk_size,
    build_chunks,
    cosine_similarity,
    split_sentences,
)


class SemanticChunker:
    """Groups semantically cohesive sentences using the project's EmbeddingProvider."""

    strategy_type: ChunkingStrategyType = ChunkingStrategyType.SEMANTIC

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self._embedding_provider = embedding_provider
        self._api_key = api_key
        self._base_url = base_url

    async def chunk(
        self,
        document: ParsedDocument,
        config: ChunkingConfig,
        *,
        project_id: str,
        document_id: str,
        embedding_model: str,
    ) -> list[Chunk]:
        segments: list[RawChunkSegment] = []

        for section in document.sections:
            sentences = split_sentences(section.content)
            if not sentences:
                continue

            if len(sentences) == 1:
                segments.append(
                    RawChunkSegment(
                        content=sentences[0],
                        page=section.page,
                        location=section.location,
                    )
                )
                continue

            vectors = await self._embedding_provider.embed_texts(
                sentences,
                model=embedding_model,
                api_key=self._api_key,
                base_url=self._base_url,
            )

            current_group: list[str] = [sentences[0]]
            for idx in range(1, len(sentences)):
                sim = cosine_similarity(vectors[idx - 1], vectors[idx])
                next_sentence = sentences[idx]
                candidate_text = " ".join([*current_group, next_sentence])

                topic_shifted = sim < config.semantic_threshold
                exceeds_size = len(candidate_text) > config.chunk_size
                current_is_large_enough = len(" ".join(current_group)) >= config.min_chunk_size

                if exceeds_size or (topic_shifted and current_is_large_enough):
                    segments.append(
                        RawChunkSegment(
                            content=" ".join(current_group),
                            page=section.page,
                            location=section.location,
                        )
                    )
                    current_group = [next_sentence]
                else:
                    current_group.append(next_sentence)

            if current_group:
                segments.append(
                    RawChunkSegment(
                        content=" ".join(current_group),
                        page=section.page,
                        location=section.location,
                    )
                )

        filtered = apply_min_chunk_size(
            segments,
            min_chunk_size=config.min_chunk_size,
            max_chunk_size=config.chunk_size,
        )
        return build_chunks(
            segments=filtered,
            document=document,
            project_id=project_id,
            document_id=document_id,
            strategy_type=self.strategy_type,
            embedding_model=embedding_model,
        )
