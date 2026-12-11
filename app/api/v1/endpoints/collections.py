"""Collections domain endpoints (Vector Store infrastructure layer)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from app.api.dependencies import get_collection_service
from app.api.schemas.collection import (
    CollectionCreateRequest,
    CollectionListResponse,
    CollectionResponse,
)
from app.services.collection_service import CollectionService

router = APIRouter(prefix="/collections", tags=["Collections"])


@router.post(
    "",
    response_model=CollectionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a vector store collection",
)
async def create_collection(
    payload: CollectionCreateRequest,
    service: CollectionService = Depends(get_collection_service),
) -> CollectionResponse:
    info = await service.create_collection(name=payload.name, metadata=payload.metadata)
    return CollectionResponse.from_entity(info)


@router.get("", response_model=CollectionListResponse, summary="List vector store collections")
async def list_collections(
    service: CollectionService = Depends(get_collection_service),
) -> CollectionListResponse:
    collections = await service.list_collections()
    items = [CollectionResponse.from_entity(c) for c in collections]
    return CollectionListResponse(items=items, total=len(items))


@router.get(
    "/{collection_id}",
    response_model=CollectionResponse,
    summary="Get vector store collection details",
)
async def get_collection(
    collection_id: str,
    service: CollectionService = Depends(get_collection_service),
) -> CollectionResponse:
    info = await service.get_collection(collection_id)
    return CollectionResponse.from_entity(info)


@router.delete(
    "/{collection_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a vector store collection",
)
async def delete_collection(
    collection_id: str,
    service: CollectionService = Depends(get_collection_service),
) -> Response:
    await service.delete_collection(collection_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
