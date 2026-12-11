"""Shared Pytest fixtures with isolated SQLite DB, Ephemeral ChromaDB, and ASGI client."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.infrastructure.persistence.database import DatabaseManager
from app.infrastructure.persistence.file_storage import LocalFileStorage
from app.infrastructure.vector_stores.chroma_store import ChromaVectorStore
from app.main import create_app


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        app_env="test",
        app_debug=False,
        log_level="WARNING",
        log_format="json",
        upload_dir=tmp_path / "uploads",
        database_url=f"sqlite+aiosqlite:///{(tmp_path / 'test.db').as_posix()}",
        chroma_mode="ephemeral",
    )


@pytest.fixture
async def vector_store() -> AsyncIterator[ChromaVectorStore]:
    store = ChromaVectorStore(mode="ephemeral")
    # Clean before test in case EphemeralClient shares in-process state
    for col in await store.list_collections():
        await store.delete_collection(col.name)
    yield store
    for col in await store.list_collections():
        await store.delete_collection(col.name)


@pytest.fixture
async def db_manager(test_settings: Settings) -> AsyncIterator[DatabaseManager]:
    manager = DatabaseManager(test_settings.database_url)
    await manager.init_models()
    yield manager
    await manager.dispose()


@pytest.fixture
def file_storage(test_settings: Settings) -> LocalFileStorage:
    return LocalFileStorage(test_settings.upload_dir)


@pytest.fixture
async def api_client(
    test_settings: Settings,
    db_manager: DatabaseManager,
    vector_store: ChromaVectorStore,
    file_storage: LocalFileStorage,
) -> AsyncIterator[AsyncClient]:
    application = create_app(
        settings=test_settings,
        db_manager=db_manager,
        vector_store=vector_store,
        file_storage=file_storage,
    )
    async with application.router.lifespan_context(application):
        transport = ASGITransport(app=application)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client
