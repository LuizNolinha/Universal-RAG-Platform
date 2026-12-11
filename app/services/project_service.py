"""Application use cases for managing Projects and their dedicated Vector Store collections."""

from __future__ import annotations

from contextlib import suppress
from datetime import UTC, datetime
from uuid import uuid4

from app.core.exceptions import ResourceConflictError, ResourceNotFoundError
from app.core.logging import get_logger
from app.domain.entities.project import (
    ChunkingConfig,
    ChunkingStrategyType,
    EmbeddingConfig,
    Project,
)
from app.domain.interfaces.repositories import FileStorage, ProjectRepository
from app.domain.interfaces.vector_store import VectorStore

logger = get_logger(__name__)


class ProjectService:
    """Orchestrates Project lifecycle across metadata DB, FileStorage, and VectorStore."""

    def __init__(
        self,
        project_repo: ProjectRepository,
        vector_store: VectorStore,
        file_storage: FileStorage,
    ) -> None:
        self._project_repo = project_repo
        self._vector_store = vector_store
        self._file_storage = file_storage

    async def create_project(
        self,
        *,
        name: str,
        description: str | None,
        chunking_strategy: ChunkingStrategyType,
        chunking_config: ChunkingConfig,
        embedding_config: EmbeddingConfig,
    ) -> Project:
        """Create a new Project with fixed chunking & embedding settings and a 1:1 collection."""
        clean_name = name.strip()
        existing = await self._project_repo.get_by_name(clean_name)
        if existing is not None:
            raise ResourceConflictError(f"A project named '{clean_name}' already exists.")

        project_id = f"proj_{uuid4().hex[:12]}"
        collection_name = project_id
        now = datetime.now(UTC)

        project = Project(
            id=project_id,
            name=clean_name,
            description=description.strip() if description else None,
            chunking_strategy=chunking_strategy,
            chunking_config=chunking_config,
            embedding_config=embedding_config,
            collection_name=collection_name,
            created_at=now,
            updated_at=now,
        )

        collection_metadata = {
            "project_id": project.id,
            "project_name": project.name,
            "chunking_strategy": project.chunking_strategy.value,
            "embedding_provider": project.embedding_config.provider.value,
            "embedding_model": project.embedding_config.model,
            "embedding_dimension": project.embedding_config.dimension,
        }

        await self._vector_store.create_collection(collection_name, metadata=collection_metadata)

        try:
            created = await self._project_repo.create(project)
        except Exception:
            # Compensating rollback to keep DB and VectorStore consistent.
            try:
                await self._vector_store.delete_collection(collection_name)
            except Exception:
                logger.warning(
                    "project_rollback_collection_failed",
                    collection_name=collection_name,
                )
            raise

        logger.info(
            "project_created",
            project_id=created.id,
            chunking_strategy=created.chunking_strategy.value,
            embedding_provider=created.embedding_config.provider.value,
            embedding_model=created.embedding_config.model,
        )
        return created

    async def list_projects(self) -> list[Project]:
        return await self._project_repo.list_all()

    async def get_project(self, project_id: str) -> Project:
        project = await self._project_repo.get_by_id(project_id)
        if project is None:
            raise ResourceNotFoundError(f"Project '{project_id}' not found.")
        return project

    async def delete_project(self, project_id: str) -> None:
        project = await self.get_project(project_id)

        with suppress(ResourceNotFoundError):
            await self._vector_store.delete_collection(project.collection_name)

        await self._file_storage.delete_project_files(project.id)
        await self._project_repo.delete(project.id)
        logger.info("project_deleted", project_id=project.id)
