"""API v1 router aggregator."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1.endpoints import collections, documents, projects, providers, rag, search

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(projects.router)
api_v1_router.include_router(documents.router)
api_v1_router.include_router(collections.router)
api_v1_router.include_router(search.router)
api_v1_router.include_router(rag.router)
api_v1_router.include_router(providers.router)
