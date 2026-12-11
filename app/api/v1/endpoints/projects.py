"""Projects domain endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from app.api.dependencies import get_project_service
from app.api.schemas.project import ProjectCreateRequest, ProjectListResponse, ProjectResponse
from app.services.project_service import ProjectService

router = APIRouter(prefix="/projects", tags=["Projects"])


@router.post(
    "",
    response_model=ProjectResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new project with fixed chunking strategy and embedding config",
)
async def create_project(
    payload: ProjectCreateRequest,
    service: ProjectService = Depends(get_project_service),
) -> ProjectResponse:
    project = await service.create_project(
        name=payload.name,
        description=payload.description,
        chunking_strategy=payload.chunking_strategy,
        chunking_config=payload.chunking_config,
        embedding_config=payload.embedding_config,
    )
    return ProjectResponse.from_entity(project)


@router.get("", response_model=ProjectListResponse, summary="List all projects")
async def list_projects(
    service: ProjectService = Depends(get_project_service),
) -> ProjectListResponse:
    projects = await service.list_projects()
    items = [ProjectResponse.from_entity(p) for p in projects]
    return ProjectListResponse(items=items, total=len(items))


@router.get("/{project_id}", response_model=ProjectResponse, summary="Get project details")
async def get_project(
    project_id: str,
    service: ProjectService = Depends(get_project_service),
) -> ProjectResponse:
    project = await service.get_project(project_id)
    return ProjectResponse.from_entity(project)


@router.delete(
    "/{project_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a project, its files, documents, and vector collection",
)
async def delete_project(
    project_id: str,
    service: ProjectService = Depends(get_project_service),
) -> Response:
    await service.delete_project(project_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
