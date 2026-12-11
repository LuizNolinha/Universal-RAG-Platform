"""Deterministic citation validator preventing LLM-fabricated IDs, files, or pages."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from app.domain.entities.chunk import RetrievedChunk
from app.domain.entities.rag import Citation

# Matches bracket groups like [S1], [S2], [S1, S3], [S1; S2]
_BRACKET_GROUP_RE = re.compile(r"\[((?:S\d+)(?:\s*[,;]\s*S\d+)*)\]")
_SINGLE_TAG_RE = re.compile(r"S\d+")

_INSUFFICIENT_MARKERS: tuple[str, ...] = (
    "não encontrei informações suficientes",
    "nao encontrei informacoes suficientes",
    "informações suficientes nos documentos",
    "insufficient information",
    "not enough information in the provided",
    "cannot find enough information",
)


@dataclass(frozen=True)
class ValidatedCitations:
    """Sanitized answer text and application-verified Citation objects."""

    cleaned_answer: str
    citations: list[Citation]
    citation_mode: Literal["explicit", "retrieved_fallback", "none"]
    sufficient_context: bool


def _to_citation(source_id: str, retrieved: RetrievedChunk) -> Citation:
    meta = retrieved.chunk.metadata
    return Citation(
        source_id=source_id,
        document_id=meta.document_id,
        filename=meta.filename,
        chunk_id=meta.chunk_id,
        page=meta.page,
        location=meta.location,
        content=retrieved.chunk.content,
        relevance_score=retrieved.relevance_score,
    )


class CitationValidator:
    """Validates LLM source markers strictly against the real retrieved chunks."""

    def validate(
        self,
        *,
        raw_answer: str,
        source_map: dict[str, RetrievedChunk],
    ) -> ValidatedCitations:
        cited_order: list[str] = []
        seen: set[str] = set()

        def _filter_group(match: re.Match[str]) -> str:
            tags = _SINGLE_TAG_RE.findall(match.group(1))
            valid_tags: list[str] = []
            for tag in tags:
                if tag in source_map:
                    valid_tags.append(tag)
                    if tag not in seen:
                        seen.add(tag)
                        cited_order.append(tag)
            if not valid_tags:
                return ""
            return "[" + ", ".join(valid_tags) + "]"

        cleaned_answer = _BRACKET_GROUP_RE.sub(_filter_group, raw_answer)
        cleaned_answer = re.sub(r"[ \t]{2,}", " ", cleaned_answer).strip()

        lower_answer = cleaned_answer.lower()
        claims_insufficient = any(marker in lower_answer for marker in _INSUFFICIENT_MARKERS)

        if cited_order:
            citations = [_to_citation(sid, source_map[sid]) for sid in cited_order]
            return ValidatedCitations(
                cleaned_answer=cleaned_answer,
                citations=citations,
                citation_mode="explicit",
                sufficient_context=not claims_insufficient,
            )

        if claims_insufficient or not source_map:
            return ValidatedCitations(
                cleaned_answer=cleaned_answer,
                citations=[],
                citation_mode="none",
                sufficient_context=False,
            )

        # Fallback when an LLM answers from context without emitting [Sn] tags:
        # still return application-verified retrieved sources rather than empty citations.
        fallback_citations = [
            _to_citation(sid, retrieved) for sid, retrieved in source_map.items()
        ]
        return ValidatedCitations(
            cleaned_answer=cleaned_answer,
            citations=fallback_citations,
            citation_mode="retrieved_fallback",
            sufficient_context=True,
        )
