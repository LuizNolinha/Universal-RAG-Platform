"""Shared utilities for chunk construction, sentence splitting, and cosine similarity."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime

from app.domain.entities.chunk import Chunk, ChunkMetadata
from app.domain.entities.document import ParsedDocument
from app.domain.entities.project import ChunkingStrategyType

_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "dr",
        "dra",
        "sr",
        "sra",
        "prof",
        "mr",
        "mrs",
        "ms",
        "st",
        "etc",
        "art",
        "no",
        "num",
        "pag",
        "pág",
        "inc",
        "ltda",
        "fig",
        "ref",
        "vs",
        "ex",
        "e.g",
        "i.e",
    }
)

_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class RawChunkSegment:
    """Intermediate text slice carrying origin metadata before Chunk creation."""

    content: str
    page: int | None = None
    location: str | None = None


def split_sentences(text: str) -> list[str]:
    """Split text into sentences while avoiding common abbreviation false splits."""
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []

    raw_parts = _SENTENCE_BOUNDARY_RE.split(normalized)
    merged: list[str] = []
    for part in raw_parts:
        candidate = part.strip()
        if not candidate:
            continue
        if merged:
            prev = merged[-1]
            # Check whether previous segment ended with a known abbreviation or decimal
            prev_word = prev.rstrip(".").split()[-1].lower() if prev.rstrip(".") else ""
            if prev.endswith(".") and (prev_word in _ABBREVIATIONS or len(prev_word) == 1):
                merged[-1] = f"{prev} {candidate}"
                continue
        merged.append(candidate)
    return merged


def apply_min_chunk_size(
    segments: list[RawChunkSegment],
    min_chunk_size: int,
    max_chunk_size: int,
) -> list[RawChunkSegment]:
    """Filter or merge tiny segments respecting min_chunk_size without dropping all content."""
    non_empty = [seg for seg in segments if seg.content.strip()]
    if not non_empty:
        return []

    kept: list[RawChunkSegment] = []
    for seg in non_empty:
        text = seg.content.strip()
        if len(text) < min_chunk_size and kept:
            prev = kept[-1]
            combined = f"{prev.content}\n{text}"
            if len(combined) <= max_chunk_size and prev.page == seg.page:
                kept[-1] = RawChunkSegment(
                    content=combined,
                    page=prev.page,
                    location=prev.location,
                )
                continue
        if len(text) >= min_chunk_size:
            kept.append(RawChunkSegment(content=text, page=seg.page, location=seg.location))

    # Never drop the entire document if all segments are shorter than min_chunk_size.
    if not kept:
        first = non_empty[0]
        combined_all = "\n\n".join(s.content.strip() for s in non_empty)
        return [
            RawChunkSegment(
                content=combined_all,
                page=first.page,
                location=first.location,
            )
        ]
    return kept


def build_chunks(
    *,
    segments: list[RawChunkSegment],
    document: ParsedDocument,
    project_id: str,
    document_id: str,
    strategy_type: ChunkingStrategyType,
    embedding_model: str,
) -> list[Chunk]:
    """Materialize traceable Chunk entities from raw segments."""
    now = datetime.now(UTC)
    chunks: list[Chunk] = []
    for idx, seg in enumerate(segments):
        chunk_id = f"{document_id}_chunk_{idx}"
        chunks.append(
            Chunk(
                id=chunk_id,
                content=seg.content,
                metadata=ChunkMetadata(
                    document_id=document_id,
                    project_id=project_id,
                    chunk_id=chunk_id,
                    filename=document.filename,
                    file_type=document.file_type,
                    chunk_index=idx,
                    page=seg.page,
                    location=seg.location,
                    chunking_strategy=strategy_type.value,
                    embedding_model=embedding_model,
                    processed_at=now,
                ),
            )
        )
    return chunks


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)
