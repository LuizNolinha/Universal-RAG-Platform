"""Vector store collection descriptor entity."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class CollectionInfo(BaseModel):
    """Metadata and vector count of a Vector Store collection."""

    name: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    vector_count: int = 0
