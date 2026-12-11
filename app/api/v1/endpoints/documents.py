"""Documents domain endpoints: upload, list, get, delete, reprocess, chunks."""

from __future__ import annotations

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    Header,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)

from app.api.dependencies import get_ingestion_service
from app.api.schemas.document import (
    ChunkResponse,
    DocumentChunksResponse,
    DocumentListResponse,
    DocumentResponse,
)
from app.core.config import Settings
from app.domain.entities.document import DocumentStatus
from app.domain.interfaces.repositories import FileStorage
from app.domain.interfaces.vector_store import VectorStore
from app.infrastructure.embeddings.factory import EmbeddingProviderFactory
from app.infrastructure.parsers.registry import ParserRegistry
from app.infrastructure.persistence.database import DatabaseManager
from app.infrastructure.persistence.repositories import (
    SQLAlchemyDocumentRepository,
    SQLAlchemyProjectRepository,
)
from app.services.chunking.factory import ChunkerFactory
from app.services.ingestion.ingestion_service import IngestionService

router = APIRouter(prefix="/documents", tags=["Documents"])


async def _run_background_ingestion(
    *,
    db_manager: DatabaseManager,
    vector_store: VectorStore,
    file_storage: FileStorage,
    parser_registry: ParserRegistry,
    chunker_factory: ChunkerFactory,
    embedding_factory: EmbeddingProviderFactory,
    settings: Settings,
    document_id: str,
    embedding_api_key: str | None,
) -> None:
    """Execute document ingestion in a fresh DB session after HTTP 202 response."""
    async with db_manager.session_factory() as session:
        service = IngestionService(
            project_repo=SQLAlchemyProjectRepository(session),
            document_repo=SQLAlchemyDocumentRepository(session),
            vector_store=vector_store,
            file_storage=file_storage,
            parser_registry=parser_registry,
            chunker_factory=chunker_factory,
            embedding_factory=embedding_factory,
            settings=settings,
        )
        await service.process_document(document_id, embedding_api_key=embedding_api_key)


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and ingest a document into a Project using its fixed chunking strategy",
)
async def upload_document(
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    project_id: str = Form(..., description="Target Project ID"),
    file: UploadFile = File(..., description="Document file to ingest"),
    async_processing: bool = Query(
        default=False,
        description="When true, returns 202 Accepted and processes in background.",
    ),
    x_embedding_api_key: str | None = Header(default=None, alias="X-Embedding-API-Key"),
    service: IngestionService = Depends(get_ingestion_service),
) -> DocumentResponse:
    content = await file.read()
    document = await service.register_upload(
        project_id=project_id,
        filename=file.filename or "",
        content=content,
    )

    if async_processing:
        response.status_code = status.HTTP_202_ACCEPTED
        background_tasks.add_task(
            _run_background_ingestion,
            db_manager=request.app.state.db_manager,
            vector_store=request.app.state.vector_store,
            file_storage=request.app.state.file_storage,
            parser_registry=request.app.state.parser_registry,
            chunker_factory=request.app.state.chunker_factory,
            embedding_factory=request.app.state.embedding_factory,
            settings=request.app.state.settings,
            document_id=document.id,
            embedding_api_key=x_embedding_api_key,
        )
        return DocumentResponse.from_entity(document)

    processed = await service.process_document(
        document.id,
        embedding_api_key=x_embedding_api_key,
    )
    return DocumentResponse.from_entity(processed)


@router.get("", response_model=DocumentListResponse, summary="List documents")
async def list_documents(
    project_id: str | None = Query(default=None, description="Filter by Project ID"),
    doc_status: DocumentStatus | None = Query(
        default=None, alias="status", description="Filter by processing status"
    ),
    service: IngestionService = Depends(get_ingestion_service),
) -> DocumentListResponse:
    docs = await service.list_documents(project_id=project_id, status=doc_status)
    items = [DocumentResponse.from_entity(d) for d in docs]
    return DocumentListResponse(items=items, total=len(items))


@router.get("/{document_id}", response_model=DocumentResponse, summary="Get document details")
async def get_document(
    document_id: str,
    service: IngestionService = Depends(get_ingestion_service),
) -> DocumentResponse:
    doc = await service.get_document(document_id)
    return DocumentResponse.from_entity(doc)


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document, its stored file, and its associated vectors",
)
async def delete_document(
    document_id: str,
    service: IngestionService = Depends(get_ingestion_service),
) -> Response:
    await service.delete_document(document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/{document_id}/reprocess",
    response_model=DocumentResponse,
    summary="Reprocess an existing document from its stored source file",
)
async def reprocess_document(
    document_id: str,
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    async_processing: bool = Query(default=False),
    x_embedding_api_key: str | None = Header(default=None, alias="X-Embedding-API-Key"),
    service: IngestionService = Depends(get_ingestion_service),
) -> DocumentResponse:
    pending_doc = await service.prepare_reprocess(document_id)

    if async_processing:
        response.status_code = status.HTTP_202_ACCEPTED
        background_tasks.add_task(
            _run_background_ingestion,
            db_manager=request.app.state.db_manager,
            vector_store=request.app.state.vector_store,
            file_storage=request.app.state.file_storage,
            parser_registry=request.app.state.parser_registry,
            chunker_factory=request.app.state.chunker_factory,
            embedding_factory=request.app.state.embedding_factory,
            settings=request.app.state.settings,
            document_id=pending_doc.id,
            embedding_api_key=x_embedding_api_key,
        )
        return DocumentResponse.from_entity(pending_doc)

    processed = await service.process_document(
        pending_doc.id,
        embedding_api_key=x_embedding_api_key,
    )
    return DocumentResponse.from_entity(processed)


@router.get(
    "/{document_id}/chunks",
    response_model=DocumentChunksResponse,
    summary="List indexed chunks for a document",
)
async def get_document_chunks(
    document_id: str,
    service: IngestionService = Depends(get_ingestion_service),
) -> DocumentChunksResponse:
    chunks = await service.get_document_chunks(document_id)
    items = [ChunkResponse.from_entity(c) for c in chunks]
    return DocumentChunksResponse(document_id=document_id, items=items, total=len(items))
