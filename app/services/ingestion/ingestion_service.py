"""Document Ingestion & Management Service orchestrating parse -> chunk -> embed -> persist."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from datetime import UTC, datetime
from uuid import uuid4

from app.core.config import Settings
from app.core.exceptions import DocumentParseError, ResourceNotFoundError
from app.core.logging import get_logger
from app.core.security import sanitize_filename, validate_file_extension, validate_file_size
from app.domain.entities.chunk import Chunk
from app.domain.entities.document import Document, DocumentStatus
from app.domain.interfaces.repositories import DocumentRepository, FileStorage, ProjectRepository
from app.domain.interfaces.vector_store import VectorStore
from app.infrastructure.embeddings.base import validate_embeddings
from app.infrastructure.embeddings.factory import EmbeddingProviderFactory
from app.infrastructure.parsers.registry import ParserRegistry
from app.services.chunking.factory import ChunkerFactory

logger = get_logger(__name__)


class IngestionService:
    """Orchestrates document lifecycle using each Project's fixed chunking & embedding config."""

    def __init__(
        self,
        *,
        project_repo: ProjectRepository,
        document_repo: DocumentRepository,
        vector_store: VectorStore,
        file_storage: FileStorage,
        parser_registry: ParserRegistry,
        chunker_factory: ChunkerFactory,
        embedding_factory: EmbeddingProviderFactory,
        settings: Settings,
    ) -> None:
        self._project_repo = project_repo
        self._document_repo = document_repo
        self._vector_store = vector_store
        self._file_storage = file_storage
        self._parser_registry = parser_registry
        self._chunker_factory = chunker_factory
        self._embedding_factory = embedding_factory
        self._settings = settings

    async def register_upload(
        self,
        *,
        project_id: str,
        filename: str,
        content: bytes,
    ) -> Document:
        """Validate upload security constraints, store raw file, and register PENDING document."""
        project = await self._project_repo.get_by_id(project_id)
        if project is None:
            raise ResourceNotFoundError(f"Project '{project_id}' not found.")

        safe_name = sanitize_filename(filename)
        allowed = self._settings.allowed_extensions | self._parser_registry.supported_extensions
        file_ext = validate_file_extension(safe_name, allowed)
        validate_file_size(len(content), self._settings.max_upload_size_bytes)

        document_id = f"doc_{uuid4().hex[:12]}"
        saved_path = await self._file_storage.save(project.id, document_id, safe_name, content)
        relative_storage = f"{project.id}/{document_id}/{saved_path.name}"
        now = datetime.now(UTC)

        document = Document(
            id=document_id,
            project_id=project.id,
            filename=safe_name,
            file_type=file_ext,
            file_size_bytes=len(content),
            storage_path=relative_storage,
            status=DocumentStatus.PENDING,
            created_at=now,
            updated_at=now,
        )
        created = await self._document_repo.create(document)
        logger.info(
            "document_registered",
            document_id=created.id,
            project_id=project.id,
            filename=created.filename,
            file_type=created.file_type,
            size_bytes=created.file_size_bytes,
        )
        return created

    async def process_document(
        self,
        document_id: str,
        *,
        embedding_api_key: str | None = None,
    ) -> Document:
        """Run parse -> chunk (project strategy) -> embed -> vector upsert for a Document."""
        document = await self._document_repo.get_by_id(document_id)
        if document is None:
            raise ResourceNotFoundError(f"Document '{document_id}' not found.")

        project = await self._project_repo.get_by_id(document.project_id)
        if project is None:
            raise ResourceNotFoundError(f"Project '{document.project_id}' not found.")

        document.status = DocumentStatus.PROCESSING
        document.error_message = None
        document = await self._document_repo.update(document)

        try:
            abs_path = self._file_storage.resolve_path(document.storage_path)
            if not abs_path.exists():
                raise DocumentParseError(
                    f"Stored source file for document '{document.id}' is missing."
                )

            parsed_doc = await asyncio.to_thread(
                self._parser_registry.parse,
                abs_path,
                document.filename,
            )

            embedder = self._embedding_factory.get_provider(project.embedding_config.provider)
            chunker = self._chunker_factory.get_chunker(
                project.chunking_strategy,
                embedding_provider=embedder,
                embedding_api_key=embedding_api_key,
                embedding_base_url=project.embedding_config.base_url,
            )

            chunks = await chunker.chunk(
                parsed_doc,
                project.chunking_config,
                project_id=project.id,
                document_id=document.id,
                embedding_model=project.embedding_config.model,
            )
            if not chunks:
                raise DocumentParseError(
                    f"Document '{document.filename}' produced zero indexable chunks."
                )

            embeddings = await embedder.embed_texts(
                [c.content for c in chunks],
                model=project.embedding_config.model,
                api_key=embedding_api_key,
                base_url=project.embedding_config.base_url,
            )

            detected_dim = validate_embeddings(
                embeddings,
                expected_count=len(chunks),
                expected_dimension=project.embedding_config.dimension,
            )

            if project.embedding_config.dimension is None and detected_dim > 0:
                await self._project_repo.update_embedding_dimension(project.id, detected_dim)

            await self._vector_store.upsert_chunks(
                project.collection_name,
                chunks=chunks,
                embeddings=embeddings,
            )

            document.status = DocumentStatus.COMPLETED
            document.chunk_count = len(chunks)
            document.error_message = None
            document.metadata = parsed_doc.metadata
            document.processed_at = datetime.now(UTC)
            updated = await self._document_repo.update(document)

            logger.info(
                "document_processed",
                document_id=updated.id,
                project_id=project.id,
                chunking_strategy=project.chunking_strategy.value,
                embedding_model=project.embedding_config.model,
                chunk_count=updated.chunk_count,
                dimension=detected_dim,
            )
            return updated

        except Exception as exc:
            with suppress(Exception):
                await self._vector_store.delete_by_document(project.collection_name, document.id)

            document.status = DocumentStatus.FAILED
            document.chunk_count = 0
            document.error_message = str(exc)
            document.processed_at = datetime.now(UTC)
            failed = await self._document_repo.update(document)

            logger.warning(
                "document_processing_failed",
                document_id=failed.id,
                project_id=project.id,
                error_type=type(exc).__name__,
                error_message=failed.error_message,
            )
            return failed

    async def prepare_reprocess(self, document_id: str) -> Document:
        """Delete existing vectors and reset Document status to PENDING before reprocessing."""
        document = await self.get_document(document_id)
        project = await self._project_repo.get_by_id(document.project_id)
        if project is None:
            raise ResourceNotFoundError(f"Project '{document.project_id}' not found.")

        await self._vector_store.delete_by_document(project.collection_name, document.id)
        document.status = DocumentStatus.PENDING
        document.chunk_count = 0
        document.error_message = None
        document.processed_at = None
        return await self._document_repo.update(document)

    async def list_documents(
        self,
        *,
        project_id: str | None = None,
        status: DocumentStatus | None = None,
    ) -> list[Document]:
        return await self._document_repo.list_documents(project_id=project_id, status=status)

    async def get_document(self, document_id: str) -> Document:
        document = await self._document_repo.get_by_id(document_id)
        if document is None:
            raise ResourceNotFoundError(f"Document '{document_id}' not found.")
        return document

    async def delete_document(self, document_id: str) -> None:
        """Delete vectors from VectorStore, raw file from storage, and metadata record."""
        document = await self.get_document(document_id)
        project = await self._project_repo.get_by_id(document.project_id)
        if project is not None:
            await self._vector_store.delete_by_document(project.collection_name, document.id)

        await self._file_storage.delete_document_file(document.storage_path)
        await self._document_repo.delete(document.id)
        logger.info(
            "document_deleted",
            document_id=document.id,
            project_id=document.project_id,
        )

    async def get_document_chunks(self, document_id: str) -> list[Chunk]:
        """Return all indexed chunks of a document ordered by chunk_index."""
        document = await self.get_document(document_id)
        project = await self._project_repo.get_by_id(document.project_id)
        if project is None:
            raise ResourceNotFoundError(f"Project '{document.project_id}' not found.")
        return await self._vector_store.get_chunks_by_document(
            project.collection_name, document.id
        )
