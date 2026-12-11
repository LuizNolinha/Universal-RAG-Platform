"""Document lifecycle and parsed content domain entities."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class DocumentStatus(StrEnum):
    """Processing states for an ingested document."""

    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class ParsedSection(BaseModel):
    """Logical segment extracted from a document preserving source location."""

    content: str
    page: int | None = None
    location: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParsedDocument(BaseModel):
    """Structured output returned by any DocumentParser adapter."""

    filename: str
    file_type: str
    sections: list[ParsedSection] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def full_text(self) -> str:
        """Concatenated text across all extracted sections."""
        return "\n\n".join(section.content for section in self.sections if section.content.strip())


class Document(BaseModel):
    """Tracked document record belonging to a Project."""

    id: str
    project_id: str
    filename: str
    file_type: str
    file_size_bytes: int
    storage_path: str
    status: DocumentStatus = DocumentStatus.PENDING
    error_message: str | None = None
    chunk_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    processed_at: datetime | None = None
