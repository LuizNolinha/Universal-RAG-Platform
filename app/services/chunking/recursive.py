"""Recursive chunking strategy respecting hierarchical document separators."""

from __future__ import annotations

from app.domain.entities.chunk import Chunk
from app.domain.entities.document import ParsedDocument
from app.domain.entities.project import ChunkingConfig, ChunkingStrategyType
from app.services.chunking.base import RawChunkSegment, apply_min_chunk_size, build_chunks


class RecursiveChunker:
    """Recursively splits content along ordered separators and merges with overlap."""

    strategy_type: ChunkingStrategyType = ChunkingStrategyType.RECURSIVE

    async def chunk(
        self,
        document: ParsedDocument,
        config: ChunkingConfig,
        *,
        project_id: str,
        document_id: str,
        embedding_model: str,
    ) -> list[Chunk]:
        separators = list(config.separators) if config.separators else ["\n\n", "\n", ". ", " ", ""]
        if "" not in separators:
            separators.append("")

        segments: list[RawChunkSegment] = []
        for section in document.sections:
            text = section.content.strip()
            if not text:
                continue
            pieces = self._split_recursive(
                text=text,
                separators=separators,
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
            )
            for piece in pieces:
                segments.append(
                    RawChunkSegment(
                        content=piece,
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

    def _split_recursive(
        self,
        *,
        text: str,
        separators: list[str],
        chunk_size: int,
        chunk_overlap: int,
    ) -> list[str]:
        if len(text) <= chunk_size:
            return [text]

        separator = separators[-1]
        remaining_separators: list[str] = []
        for idx, candidate in enumerate(separators):
            if candidate == "" or candidate in text:
                separator = candidate
                remaining_separators = separators[idx + 1 :]
                break

        if separator == "":
            step = max(1, chunk_size - chunk_overlap)
            return [
                text[i : i + chunk_size].strip()
                for i in range(0, len(text), step)
                if text[i : i + chunk_size].strip()
            ]

        raw_splits = [part.strip() for part in text.split(separator) if part.strip()]
        atomic_pieces: list[str] = []
        for piece in raw_splits:
            if len(piece) <= chunk_size:
                atomic_pieces.append(piece)
            elif remaining_separators:
                atomic_pieces.extend(
                    self._split_recursive(
                        text=piece,
                        separators=remaining_separators,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                )
            else:
                step = max(1, chunk_size - chunk_overlap)
                atomic_pieces.extend(
                    piece[i : i + chunk_size].strip()
                    for i in range(0, len(piece), step)
                    if piece[i : i + chunk_size].strip()
                )

        return self._merge_with_overlap(
            pieces=atomic_pieces,
            joiner=separator if separator.strip() == "" else f"{separator}",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    @staticmethod
    def _merge_with_overlap(
        *,
        pieces: list[str],
        joiner: str,
        chunk_size: int,
        chunk_overlap: int,
    ) -> list[str]:
        merged: list[str] = []
        current_parts: list[str] = []
        current_len = 0
        joiner_len = len(joiner)

        for piece in pieces:
            piece_len = len(piece)
            projected = (
                current_len + (joiner_len if current_parts else 0) + piece_len
            )
            if current_parts and projected > chunk_size:
                merged.append(joiner.join(current_parts).strip())
                # Keep trailing pieces fitting within chunk_overlap
                overlap_parts: list[str] = []
                overlap_len = 0
                if chunk_overlap > 0:
                    for prev in reversed(current_parts):
                        add_len = len(prev) + (joiner_len if overlap_parts else 0)
                        if overlap_len + add_len > chunk_overlap:
                            break
                        overlap_parts.insert(0, prev)
                        overlap_len += add_len
                current_parts = overlap_parts
                current_len = overlap_len

            current_parts.append(piece)
            current_len = len(joiner.join(current_parts))

        if current_parts:
            merged.append(joiner.join(current_parts).strip())

        return [m for m in merged if m]
