"""Integration tests for Etapa 3: full Document Ingestion, Chunks, Reprocess, Delete & Async."""

from __future__ import annotations

import asyncio
import hashlib
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any

from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.domain.entities.project import EmbeddingProviderType
from app.infrastructure.embeddings.factory import EmbeddingProviderFactory
from app.infrastructure.persistence.database import DatabaseManager
from app.infrastructure.persistence.file_storage import LocalFileStorage
from app.infrastructure.vector_stores.chroma_store import ChromaVectorStore
from app.main import create_app


class _DeterministicFakeEmbedder:
    """Offline deterministic embedder producing stable vectors of configurable dimension."""

    def __init__(
        self,
        provider_type: EmbeddingProviderType = EmbeddingProviderType.SENTENCE_TRANSFORMERS,
        dimension: int = 8,
    ) -> None:
        self.provider_type = provider_type
        self.dimension = dimension

    async def embed_texts(
        self,
        texts: list[str],
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        batch_size: int = 32,
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vec = [round(digest[i % len(digest)] / 255.0, 4) for i in range(self.dimension)]
            if sum(vec) == 0:
                vec[0] = 1.0
            vectors.append(vec)
        return vectors

    async def embed_query(
        self,
        query: str,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> list[float]:
        return (await self.embed_texts([query], model))[0]


def _make_fake_embedding_factory(dimension: int = 8) -> EmbeddingProviderFactory:
    return EmbeddingProviderFactory(
        providers={
            EmbeddingProviderType.SENTENCE_TRANSFORMERS: _DeterministicFakeEmbedder(
                EmbeddingProviderType.SENTENCE_TRANSFORMERS, dimension=dimension
            ),
            EmbeddingProviderType.OLLAMA: _DeterministicFakeEmbedder(
                EmbeddingProviderType.OLLAMA, dimension=dimension
            ),
            EmbeddingProviderType.OPENAI: _DeterministicFakeEmbedder(
                EmbeddingProviderType.OPENAI, dimension=dimension
            ),
        }
    )


async def _create_test_client(
    tmp_path: Path,
    vector_store: ChromaVectorStore,
    *,
    embedding_dimension: int = 8,
) -> tuple[
    AsyncClient,
    DatabaseManager,
    LocalFileStorage,
    AbstractAsyncContextManager[Any],
]:
    settings = Settings(
        app_env="test",
        log_level="WARNING",
        upload_dir=tmp_path / "uploads",
        database_url=f"sqlite+aiosqlite:///{(tmp_path / 'ing.db').as_posix()}",
        chroma_mode="ephemeral",
    )
    db = DatabaseManager(settings.database_url)
    await db.init_models()
    storage = LocalFileStorage(settings.upload_dir)
    app = create_app(
        settings=settings,
        db_manager=db,
        vector_store=vector_store,
        file_storage=storage,
        embedding_factory=_make_fake_embedding_factory(embedding_dimension),
    )
    lifespan_cm = app.router.lifespan_context(app)
    await lifespan_cm.__aenter__()
    client = AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver")
    return client, db, storage, lifespan_cm


async def test_upload_chunks_reprocess_and_delete_flow(
    tmp_path: Path,
    vector_store: ChromaVectorStore,
) -> None:
    client, db, storage, lifespan_cm = await _create_test_client(tmp_path, vector_store)
    try:
        # 1. Create project with fixed recursive chunking strategy
        proj_res = await client.post(
            "/api/v1/projects",
            json={
                "name": "Projeto Documentos",
                "chunking_strategy": "recursive",
                "chunking_config": {"chunk_size": 150, "chunk_overlap": 20, "min_chunk_size": 20},
                "embedding_config": {
                    "provider": "sentence_transformers",
                    "model": "test-mini-v1",
                },
            },
        )
        assert proj_res.status_code == 201
        project = proj_res.json()
        project_id = project["id"]
        collection_name = project["collection_name"]
        assert project["embedding_config"]["dimension"] is None

        # 2. Upload a Markdown document
        md_content = (
            b"# Politica Comercial\n"
            b"O prazo de pagamento padrao para contratos corporativos e de 30 dias.\n\n"
            b"## Reajuste Anual\n"
            b"Os contratos sao reajustados anualmente pelo IPCA acumulado em 12 meses.\n"
        )

        upload_res = await client.post(
            "/api/v1/documents/upload",
            data={"project_id": project_id},
            files={"file": ("politica.md", md_content, "text/markdown")},
        )
        assert upload_res.status_code == 201
        doc = upload_res.json()
        doc_id = doc["id"]
        assert doc["status"] == "COMPLETED"
        assert doc["chunk_count"] >= 2
        assert doc["file_type"] == ".md"
        assert doc["error_message"] is None

        # Embedding dimension must now be pinned on the project
        proj_after = (await client.get(f"/api/v1/projects/{project_id}")).json()
        assert proj_after["embedding_config"]["dimension"] == 8
        assert proj_after["document_count"] == 1

        # 3. Inspect chunks & verify traceability metadata
        chunks_res = await client.get(f"/api/v1/documents/{doc_id}/chunks")
        assert chunks_res.status_code == 200
        chunks_body = chunks_res.json()
        assert chunks_body["total"] == doc["chunk_count"]
        first_chunk = chunks_body["items"][0]
        assert first_chunk["document_id"] == doc_id
        assert first_chunk["project_id"] == project_id
        assert first_chunk["filename"] == "politica.md"
        assert first_chunk["chunking_strategy"] == "recursive"
        assert first_chunk["embedding_model"] == "test-mini-v1"
        assert first_chunk["location"].startswith("heading:")

        # 4. List documents filtered by project and status
        list_res = await client.get(
            "/api/v1/documents",
            params={"project_id": project_id, "status": "COMPLETED"},
        )
        assert list_res.status_code == 200
        assert list_res.json()["total"] == 1

        # 5. Reprocess document idempotently
        reproc_res = await client.post(f"/api/v1/documents/{doc_id}/reprocess")
        assert reproc_res.status_code == 200
        assert reproc_res.json()["status"] == "COMPLETED"
        assert reproc_res.json()["chunk_count"] == doc["chunk_count"]

        col_info = await vector_store.get_collection(collection_name)
        assert col_info is not None
        assert col_info.vector_count == doc["chunk_count"]

        # 6. Delete document -> removes DB row, stored file, and vectors
        del_res = await client.delete(f"/api/v1/documents/{doc_id}")
        assert del_res.status_code == 204
        assert (await client.get(f"/api/v1/documents/{doc_id}")).status_code == 404

        col_after_del = await vector_store.get_collection(collection_name)
        assert col_after_del is not None
        assert col_after_del.vector_count == 0
        assert not list((storage.base_dir / project_id).rglob("politica.md"))
    finally:
        await client.aclose()
        await lifespan_cm.__aexit__(None, None, None)
        await db.dispose()


async def test_corrupted_file_records_failed_status_and_invalid_extension_rejected(
    tmp_path: Path,
    vector_store: ChromaVectorStore,
) -> None:
    client, db, _storage, lifespan_cm = await _create_test_client(tmp_path, vector_store)
    try:
        proj = (
            await client.post(
                "/api/v1/projects",
                json={"name": "Projeto Erros", "chunking_strategy": "sentence"},
            )
        ).json()
        project_id = proj["id"]

        # Disallowed file extension fails fast with 415
        bad_ext = await client.post(
            "/api/v1/documents/upload",
            data={"project_id": project_id},
            files={"file": ("script.exe", b"MZ...", "application/octet-stream")},
        )
        assert bad_ext.status_code == 415

        # Corrupted JSON records FAILED document with error_message
        corrupted = await client.post(
            "/api/v1/documents/upload",
            data={"project_id": project_id},
            files={"file": ("broken.json", b"{not valid json", "application/json")},
        )
        assert corrupted.status_code == 201
        doc = corrupted.json()
        assert doc["status"] == "FAILED"
        assert doc["chunk_count"] == 0
        assert doc["error_message"] is not None
        assert "Invalid JSON" in doc["error_message"]
    finally:
        await client.aclose()
        await lifespan_cm.__aexit__(None, None, None)
        await db.dispose()


async def test_dimension_mismatch_blocks_mixed_embeddings_in_project(
    tmp_path: Path,
    vector_store: ChromaVectorStore,
) -> None:
    # Embedder returns 8-d vectors, but project is pinned to 4-d vectors
    client, db, _storage, lifespan_cm = await _create_test_client(
        tmp_path, vector_store, embedding_dimension=8
    )
    try:
        proj = (
            await client.post(
                "/api/v1/projects",
                json={
                    "name": "Projeto Dimensao Fixa",
                    "chunking_strategy": "fixed_size",
                    "embedding_config": {
                        "provider": "sentence_transformers",
                        "model": "test-4d",
                        "dimension": 4,
                    },
                },
            )
        ).json()

        res = await client.post(
            "/api/v1/documents/upload",
            data={"project_id": proj["id"]},
            files={"file": ("nota.txt", b"Texto valido para teste de dimensao.", "text/plain")},
        )
        assert res.status_code == 201
        doc = res.json()
        assert doc["status"] == "FAILED"
        assert "dimension mismatch" in (doc["error_message"] or "").lower()

        col = await vector_store.get_collection(proj["collection_name"])
        assert col is not None
        assert col.vector_count == 0
    finally:
        await client.aclose()
        await lifespan_cm.__aexit__(None, None, None)
        await db.dispose()


async def test_async_upload_returns_202_and_completes_in_background(
    tmp_path: Path,
    vector_store: ChromaVectorStore,
) -> None:
    client, db, _storage, lifespan_cm = await _create_test_client(tmp_path, vector_store)
    try:
        proj = (
            await client.post(
                "/api/v1/projects",
                json={"name": "Projeto Async", "chunking_strategy": "semantic"},
            )
        ).json()

        res = await client.post(
            "/api/v1/documents/upload",
            params={"async_processing": "true"},
            data={"project_id": proj["id"]},
            files={
                "file": (
                    "artigo.txt",
                    b"Primeira sentenca sobre engenharia. Segunda sentenca sobre RAG.",
                    "text/plain",
                )
            },
        )
        assert res.status_code == 202
        doc_id = res.json()["id"]
        assert res.json()["status"] == "PENDING"

        # Poll briefly until background task finishes
        final_status = "PENDING"
        for _ in range(20):
            check = (await client.get(f"/api/v1/documents/{doc_id}")).json()
            final_status = check["status"]
            if final_status in ("COMPLETED", "FAILED"):
                break
            await asyncio.sleep(0.05)

        assert final_status == "COMPLETED"
    finally:
        await client.aclose()
        await lifespan_cm.__aexit__(None, None, None)
        await db.dispose()
