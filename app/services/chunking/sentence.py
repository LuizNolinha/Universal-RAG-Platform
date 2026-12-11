"""Sentence-based chunking strategy preserving natural sentence boundaries."""

from __future__ import annotations

from app.domain.entities.chunk import Chunk
from app.domain.entities.document import ParsedDocument
from app.domain.entities.project import ChunkingConfig, ChunkingStrategyType
from app.services.chunking.base import (
    RawChunkSegment,
    apply_min_chunk_size,
    build_chunks,
    split_sentences,
)


class SentenceChunker:
    """Groups whole sentences up to chunk_size with sentence-level overlap."""

    strategy_type: ChunkingStrategyType = ChunkingStrategyType.SENTENCE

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

            current: list[str] = []
            current_len = 0

            for sentence in sentences:
                # If a single sentence exceeds chunk_size, emit it directly as its own slice
                if len(sentence) > config.chunk_size:
                    if current:
                        segments.append(
                            RawChunkSegment(
                                content=" ".join(current),
                                page=section.page,
                                location=section.location,
                            )
                        )
                        current = []
                        current_len = 0
                    step = max(1, config.chunk_size - config.chunk_overlap)
                    for idx in range(0, len(sentence), step):
                        part = sentence[idx : idx + config.chunk_size].strip()
                        if part:
                            segments.append(
                                RawChunkSegment(
                                    content=part,
                                    page=section.page,
                                    location=section.location,
                                )
                            )
                    continue

                projected = current_len + (1 if current else 0) + len(sentence)
                if current and projected > config.chunk_size:
                    segments.append(
                        RawChunkSegment(
                            content=" ".join(current),
                            page=section.page,
                            location=section.location,
                        )
                    )
                    # Build sentence overlap from the tail of current chunk
                    overlap: list[str] = []
                    overlap_len = 0
                    if config.chunk_overlap > 0:
                        for prev_sent in reversed(current):
                            extra = len(prev_sent) + (1 if overlap else 0)
                            if overlap_len + extra > config.chunk_overlap:
                                break
                            overlap.insert(0, prev_sent)
                            overlap_len += extra
                    current = overlap
                    current_len = overlap_len

                current.append(sentence)
                current_len = len(" ".join(current))

            if current:
                segments.append(
                    RawChunkSegment(
                        content=" ".join(current),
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
