"""Fixed Size chunking strategy supporting characters and token counts."""

from __future__ import annotations

import re

from app.domain.entities.chunk import Chunk
from app.domain.entities.document import ParsedDocument
from app.domain.entities.project import ChunkingConfig, ChunkingStrategyType, LengthUnit
from app.services.chunking.base import RawChunkSegment, apply_min_chunk_size, build_chunks

_TOKEN_RE = re.compile(r"\S+")


class FixedSizeChunker:
    """Splits document sections into fixed-size sliding windows with overlap."""

    strategy_type: ChunkingStrategyType = ChunkingStrategyType.FIXED_SIZE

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
        step = max(1, config.chunk_size - config.chunk_overlap)

        for section in document.sections:
            text = section.content.strip()
            if not text:
                continue

            if config.length_unit == LengthUnit.TOKENS:
                tokens = _TOKEN_RE.findall(text)
                if len(tokens) <= config.chunk_size:
                    segments.append(
                        RawChunkSegment(
                            content=" ".join(tokens),
                            page=section.page,
                            location=section.location,
                        )
                    )
                    continue
                for start in range(0, len(tokens), step):
                    window = tokens[start : start + config.chunk_size]
                    if not window:
                        break
                    segments.append(
                        RawChunkSegment(
                            content=" ".join(window),
                            page=section.page,
                            location=section.location,
                        )
                    )
                    if start + config.chunk_size >= len(tokens):
                        break
            else:
                if len(text) <= config.chunk_size:
                    segments.append(
                        RawChunkSegment(
                            content=text,
                            page=section.page,
                            location=section.location,
                        )
                    )
                    continue
                for start in range(0, len(text), step):
                    piece = text[start : start + config.chunk_size].strip()
                    if piece:
                        segments.append(
                            RawChunkSegment(
                                content=piece,
                                page=section.page,
                                location=section.location,
                            )
                        )
                    if start + config.chunk_size >= len(text):
                        break

        filtered = apply_min_chunk_size(
            segments,
            min_chunk_size=config.min_chunk_size,
            max_chunk_size=config.chunk_size
            if config.length_unit == LengthUnit.CHARACTERS
            else config.chunk_size * 12,
        )
        return build_chunks(
            segments=filtered,
            document=document,
            project_id=project_id,
            document_id=document_id,
            strategy_type=self.strategy_type,
            embedding_model=embedding_model,
        )
