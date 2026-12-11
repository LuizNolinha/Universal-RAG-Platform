"""Local filesystem document storage with strict path traversal protection."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

from app.core.security import resolve_safe_path, sanitize_filename


class LocalFileStorage:
    """Stores raw uploaded files under an isolated directory root."""

    def __init__(self, base_dir: Path) -> None:
        self._base_dir = base_dir.resolve()
        self._base_dir.mkdir(parents=True, exist_ok=True)

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    async def save(
        self, project_id: str, document_id: str, filename: str, content: bytes
    ) -> Path:
        """Persist raw bytes inside base_dir/project_id/document_id/sanitized_filename."""
        safe_name = sanitize_filename(filename)
        target_path = resolve_safe_path(self._base_dir, project_id, document_id, safe_name)

        def _write() -> Path:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_bytes(content)
            return target_path

        return await asyncio.to_thread(_write)

    def resolve_path(self, storage_path: str) -> Path:
        """Resolve a stored relative path safely inside base_dir."""
        parts = [part for part in storage_path.replace("\\", "/").split("/") if part]
        return resolve_safe_path(self._base_dir, *parts)

    async def delete_document_file(self, storage_path: str) -> None:
        """Delete a stored file and clean up its document directory if empty."""
        target = self.resolve_path(storage_path)

        def _remove() -> None:
            if target.exists() and target.is_file():
                target.unlink()
            parent = target.parent
            if parent != self._base_dir and parent.exists() and not any(parent.iterdir()):
                parent.rmdir()

        await asyncio.to_thread(_remove)

    async def delete_project_files(self, project_id: str) -> None:
        """Delete all stored files belonging to a project."""
        project_dir = resolve_safe_path(self._base_dir, project_id)

        def _remove_tree() -> None:
            if project_dir.exists() and project_dir.is_dir():
                shutil.rmtree(project_dir)

        await asyncio.to_thread(_remove_tree)
