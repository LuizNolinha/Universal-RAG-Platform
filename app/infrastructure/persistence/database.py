"""Async SQLAlchemy database engine, session factory, and health checks."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Base declarative class for SQLAlchemy ORM models."""


class DatabaseManager:
    """Manages async engine lifecycle and session creation."""

    def __init__(self, database_url: str, *, echo: bool = False) -> None:
        self._database_url = database_url
        self._ensure_sqlite_parent_dir(database_url)
        self._engine: AsyncEngine = create_async_engine(
            database_url,
            echo=echo,
            future=True,
        )
        if database_url.startswith("sqlite"):
            self._enable_sqlite_foreign_keys(self._engine)
        self._session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            bind=self._engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )

    @staticmethod
    def _ensure_sqlite_parent_dir(database_url: str) -> None:
        prefix = "sqlite+aiosqlite:///"
        if not database_url.startswith(prefix):
            return
        raw_path = database_url[len(prefix) :]
        if not raw_path or raw_path == ":memory:":
            return
        db_path = Path(raw_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _enable_sqlite_foreign_keys(engine: AsyncEngine) -> None:
        @event.listens_for(engine.sync_engine, "connect")
        def _set_sqlite_pragma(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    @property
    def engine(self) -> AsyncEngine:
        return self._engine

    @property
    def session_factory(self) -> async_sessionmaker[AsyncSession]:
        return self._session_factory

    async def init_models(self) -> None:
        """Create database tables if they do not exist."""
        # Import models to guarantee metadata registration before create_all.
        from app.infrastructure.persistence import models as _models  # noqa: F401

        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def session(self) -> AsyncIterator[AsyncSession]:
        """Yield a managed AsyncSession."""
        async with self._session_factory() as session:
            yield session

    async def health_check(self) -> bool:
        """Verify database connectivity."""
        try:
            async with self._engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    async def dispose(self) -> None:
        """Close engine connection pool cleanly."""
        await self._engine.dispose()
