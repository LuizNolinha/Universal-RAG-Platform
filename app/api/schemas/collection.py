"""Separate Request and Response Pydantic schemas for Collections."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.domain.entities.collection import CollectionInfo


class CollectionCreateRequest(BaseModel):
    name: str = Field(min_length=3, max_length=63, examples=["legal_docs"])
    metadata: dict[str, Any] = Field(default_factory=dict)


class CollectionResponse(BaseModel):
    id: str
    name: str
    metadata: dict[str, Any]
    vector_count: int

    @classmethod
    def from_entity(cls, entity: CollectionInfo) -> CollectionResponse:
        return cls(
            id=entity.name,
            name=entity.name,
            metadata=entity.metadata,
            vector_count=entity.vector_count,
        )


class CollectionListResponse(BaseModel):
    items: list[CollectionResponse]
    total: int
