"""Application settings separated by environment."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized typed configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "Universal RAG Platform"
    app_version: str = "0.1.0"
    app_env: Literal["development", "production", "test"] = "development"
    app_debug: bool = False
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"
    log_format: Literal["json", "console"] = "json"

    # Security & Uploads (None or 0 = unlimited for local study)
    max_upload_size_mb: int | None = Field(default=None, ge=0)
    upload_dir: Path = Path("./data/uploads")
    allowed_extensions: frozenset[str] = frozenset(
        {".pdf", ".txt", ".md", ".docx", ".csv", ".json", ".html", ".htm", ".xlsx"}
    )
    cors_allow_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "http://localhost:3000",
        ]
    )

    # Metadata Database
    database_url: str = "sqlite+aiosqlite:///./data/metadata.db"

    # Vector Store (ChromaDB)
    chroma_mode: Literal["http", "persistent", "ephemeral"] = "persistent"
    chroma_host: str = "localhost"
    chroma_port: int = 8000
    chroma_ssl: bool = False
    chroma_persist_dir: Path = Path("./data/chroma")

    # External Providers
    ollama_base_url: str = "http://localhost:11434"
    openai_base_url: str = "https://api.openai.com/v1"
    anthropic_base_url: str = "https://api.anthropic.com"
    gemini_base_url: str = "https://generativelanguage.googleapis.com"
    external_request_timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)

    @property
    def max_upload_size_bytes(self) -> int | None:
        """Maximum allowed upload payload size in bytes, or None when unlimited."""
        if not self.max_upload_size_mb:
            return None
        return self.max_upload_size_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
