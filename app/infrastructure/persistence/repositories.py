"""SQLAlchemy implementations of ProjectRepository and DocumentRepository."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, cast

from sqlalchemy import delete, func, select
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ResourceNotFoundError
from app.domain.entities.document import Document, DocumentStatus
from app.domain.entities.project import (
    ChunkingConfig,
    ChunkingStrategyType,
    EmbeddingConfig,
    EmbeddingProviderType,
    Project,
)
from app.infrastructure.persistence.models import DocumentORM, ProjectORM


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _to_project_entity(row: ProjectORM, document_count: int = 0) -> Project:
    return Project(
        id=row.id,
        name=row.name,
        description=row.description,
        chunking_strategy=ChunkingStrategyType(row.chunking_strategy),
        chunking_config=ChunkingConfig.model_validate(row.chunking_config_json),
        embedding_config=EmbeddingConfig(
            provider=EmbeddingProviderType(row.embedding_provider),
            model=row.embedding_model,
            dimension=row.embedding_dimension,
            base_url=row.embedding_base_url,
        ),
        collection_name=row.collection_name,
        document_count=document_count,
        created_at=_ensure_utc(row.created_at),
        updated_at=_ensure_utc(row.updated_at),
    )


def _to_document_entity(row: DocumentORM) -> Document:
    return Document(
        id=row.id,
        project_id=row.project_id,
        filename=row.filename,
        file_type=row.file_type,
        file_size_bytes=row.file_size_bytes,
        storage_path=row.storage_path,
        status=DocumentStatus(row.status),
        error_message=row.error_message,
        chunk_count=row.chunk_count,
        metadata=dict(row.metadata_json or {}),
        created_at=_ensure_utc(row.created_at),
        updated_at=_ensure_utc(row.updated_at),
        processed_at=_ensure_utc(row.processed_at) if row.processed_at else None,
    )


class SQLAlchemyProjectRepository:
    """Async SQLAlchemy repository for Project entities."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, project: Project) -> Project:
        row = ProjectORM(
            id=project.id,
            name=project.name,
            description=project.description,
            chunking_strategy=project.chunking_strategy.value,
            chunking_config_json=project.chunking_config.model_dump(mode="json"),
            embedding_provider=project.embedding_config.provider.value,
            embedding_model=project.embedding_config.model,
            embedding_dimension=project.embedding_config.dimension,
            embedding_base_url=project.embedding_config.base_url,
            collection_name=project.collection_name,
            created_at=project.created_at,
            updated_at=project.updated_at,
        )
        self._session.add(row)
        await self._session.commit()
        await self._session.refresh(row)
        return _to_project_entity(row, document_count=0)

    async def get_by_id(self, project_id: str) -> Project | None:
        stmt = (
            select(ProjectORM, func.count(DocumentORM.id))
            .outerjoin(DocumentORM, DocumentORM.project_id == ProjectORM.id)
            .where(ProjectORM.id == project_id)
            .group_by(ProjectORM.id)
        )
        result = await self._session.execute(stmt)
        record = result.first()
        if record is None:
            return None
        row, doc_count = record
        return _to_project_entity(row, document_count=int(doc_count))

    async def get_by_name(self, name: str) -> Project | None:
        stmt = (
            select(ProjectORM, func.count(DocumentORM.id))
            .outerjoin(DocumentORM, DocumentORM.project_id == ProjectORM.id)
            .where(func.lower(ProjectORM.name) == name.strip().lower())
            .group_by(ProjectORM.id)
        )
        result = await self._session.execute(stmt)
        record = result.first()
        if record is None:
            return None
        row, doc_count = record
        return _to_project_entity(row, document_count=int(doc_count))

    async def list_all(self) -> list[Project]:
        stmt = (
            select(ProjectORM, func.count(DocumentORM.id))
            .outerjoin(DocumentORM, DocumentORM.project_id == ProjectORM.id)
            .group_by(ProjectORM.id)
            .order_by(ProjectORM.created_at.desc())
        )
        result = await self._session.execute(stmt)
        return [_to_project_entity(row, document_count=int(cnt)) for row, cnt in result.all()]

    async def update_embedding_dimension(self, project_id: str, dimension: int) -> Project:
        row = await self._session.get(ProjectORM, project_id)
        if row is None:
            raise ResourceNotFoundError(f"Project '{project_id}' not found.")
        row.embedding_dimension = dimension
        row.updated_at = datetime.now(UTC)
        await self._session.commit()
        updated = await self.get_by_id(project_id)
        assert updated is not None
        return updated

    async def delete(self, project_id: str) -> bool:
        row = await self._session.get(ProjectORM, project_id)
        if row is None:
            return False
        await self._session.delete(row)
        await self._session.commit()
        return True


class SQLAlchemyDocumentRepository:
    """Async SQLAlchemy repository for Document entities."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, document: Document) -> Document:
        row = DocumentORM(
            id=document.id,
            project_id=document.project_id,
            filename=document.filename,
            file_type=document.file_type,
            file_size_bytes=document.file_size_bytes,
            storage_path=document.storage_path,
            status=document.status.value,
            error_message=document.error_message,
            chunk_count=document.chunk_count,
            metadata_json=document.metadata,
            created_at=document.created_at,
            updated_at=document.updated_at,
            processed_at=document.processed_at,
        )
        self._session.add(row)
        await self._session.commit()
        await self._session.refresh(row)
        return _to_document_entity(row)

    async def get_by_id(self, document_id: str) -> Document | None:
        row = await self._session.get(DocumentORM, document_id)
        return _to_document_entity(row) if row is not None else None

    async def list_documents(
        self,
        *,
        project_id: str | None = None,
        status: DocumentStatus | None = None,
    ) -> list[Document]:
        stmt = select(DocumentORM).order_by(DocumentORM.created_at.desc())
        if project_id is not None:
            stmt = stmt.where(DocumentORM.project_id == project_id)
        if status is not None:
            stmt = stmt.where(DocumentORM.status == status.value)
        result = await self._session.execute(stmt)
        return [_to_document_entity(row) for row in result.scalars().all()]

    async def update(self, document: Document) -> Document:
        row = await self._session.get(DocumentORM, document.id)
        if row is None:
            raise ResourceNotFoundError(f"Document '{document.id}' not found.")
        row.status = document.status.value
        row.error_message = document.error_message
        row.chunk_count = document.chunk_count
        row.metadata_json = document.metadata
        row.updated_at = datetime.now(UTC)
        row.processed_at = document.processed_at
        await self._session.commit()
        await self._session.refresh(row)
        return _to_document_entity(row)

    async def delete(self, document_id: str) -> bool:
        row = await self._session.get(DocumentORM, document_id)
        if row is None:
            return False
        await self._session.delete(row)
        await self._session.commit()
        return True

    async def delete_by_project(self, project_id: str) -> int:
        stmt = delete(DocumentORM).where(DocumentORM.project_id == project_id)
        result = cast(CursorResult[Any], await self._session.execute(stmt))
        await self._session.commit()
        return int(result.rowcount or 0)
