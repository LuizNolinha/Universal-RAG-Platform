"""Persistence repository and file storage port interfaces."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from app.domain.entities.document import Document, DocumentStatus
from app.domain.entities.project import Project


@runtime_checkable
class ProjectRepository(Protocol):
    """Persistence contract for Project entities."""

    async def create(self, project: Project) -> Project: ...

    async def get_by_id(self, project_id: str) -> Project | None: ...

    async def get_by_name(self, name: str) -> Project | None: ...

    async def list_all(self) -> list[Project]: ...

    async def update_embedding_dimension(self, project_id: str, dimension: int) -> Project: ...

    async def delete(self, project_id: str) -> bool: ...


@runtime_checkable
class DocumentRepository(Protocol):
    """Persistence contract for Document entities."""

    async def create(self, document: Document) -> Document: ...

    async def get_by_id(self, document_id: str) -> Document | None: ...

    async def list_documents(
        self,
        *,
        project_id: str | None = None,
        status: DocumentStatus | None = None,
    ) -> list[Document]: ...

    async def update(self, document: Document) -> Document: ...

    async def delete(self, document_id: str) -> bool: ...

    async def delete_by_project(self, project_id: str) -> int: ...


@runtime_checkable
class FileStorage(Protocol):
    """Contract for storing and retrieving raw uploaded documents."""

    async def save(
        self, project_id: str, document_id: str, filename: str, content: bytes
    ) -> Path: ...

    async def delete_document_file(self, storage_path: str) -> None: ...

    async def delete_project_files(self, project_id: str) -> None: ...

    def resolve_path(self, storage_path: str) -> Path: ...
