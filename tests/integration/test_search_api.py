"""Integration tests for Etapa 4: LLM-free /api/v1/search scoped strictly by Project."""

from __future__ import annotations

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


class _SemanticKeywordEmbedder:
    """Deterministic keyword-projection embedder enabling realistic semantic search tests."""

    provider_type = EmbeddingProviderType.SENTENCE_TRANSFORMERS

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
            lower = text.lower()
            v_fin = 1.0 if any(k in lower for k in ("pagamento", "fatura", "30 dias")) else 0.05
            v_sec = 1.0 if any(k in lower for k in ("seguranca", "criptografia", "token")) else 0.05
            v_med = 1.0 if any(k in lower for k in ("receita", "clinica", "paciente")) else 0.05
            vectors.append([v_fin, v_sec, v_med])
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


async def _build_search_client(
    tmp_path: Path,
    vector_store: ChromaVectorStore,
) -> tuple[AsyncClient, DatabaseManager, AbstractAsyncContextManager[Any]]:
    settings = Settings(
        app_env="test",
        log_level="WARNING",
        upload_dir=tmp_path / "uploads",
        database_url=f"sqlite+aiosqlite:///{(tmp_path / 'search.db').as_posix()}",
        chroma_mode="ephemeral",
    )
    db = DatabaseManager(settings.database_url)
    await db.init_models()
    embedder = _SemanticKeywordEmbedder()
    factory = EmbeddingProviderFactory(
        providers={EmbeddingProviderType.SENTENCE_TRANSFORMERS: embedder}
    )
    app = create_app(
        settings=settings,
        db_manager=db,
        vector_store=vector_store,
        file_storage=LocalFileStorage(settings.upload_dir),
        embedding_factory=factory,
    )
    lifespan_cm = app.router.lifespan_context(app)
    await lifespan_cm.__aenter__()
    client = AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver")
    return client, db, lifespan_cm


async def test_search_is_isolated_per_project_and_works_without_llm(
    tmp_path: Path,
    vector_store: ChromaVectorStore,
) -> None:
    client, db, lifespan_cm = await _build_search_client(tmp_path, vector_store)
    try:
        # Project A: Finance & Security docs
        proj_a = (
            await client.post(
                "/api/v1/projects",
                json={
                    "name": "Projeto Juridico",
                    "chunking_strategy": "recursive",
                    "chunking_config": {
                        "chunk_size": 200,
                        "chunk_overlap": 20,
                        "min_chunk_size": 10,
                    },
                },
            )
        ).json()

        # Project B: Medical docs
        proj_b = (
            await client.post(
                "/api/v1/projects",
                json={
                    "name": "Projeto Saude",
                    "chunking_strategy": "sentence",
                    "chunking_config": {
                        "chunk_size": 200,
                        "chunk_overlap": 20,
                        "min_chunk_size": 10,
                    },
                },
            )
        ).json()

        doc_fin = (
            await client.post(
                "/api/v1/documents/upload",
                data={"project_id": proj_a["id"]},
                files={
                    "file": (
                        "contrato.txt",
                        b"O prazo de pagamento da fatura e de 30 dias corridos.",
                        "text/plain",
                    )
                },
            )
        ).json()

        await client.post(
            "/api/v1/documents/upload",
            data={"project_id": proj_a["id"]},
            files={
                "file": (
                    "seguranca.md",
                    b"# Seguranca\nTodos os dados trafegam com criptografia e token seguro.",
                    "text/markdown",
                )
            },
        )

        await client.post(
            "/api/v1/documents/upload",
            data={"project_id": proj_b["id"]},
            files={
                "file": (
                    "clinica.txt",
                    b"O paciente deve apresentar a receita medica na clinica.",
                    "text/plain",
                )
            },
        )

        # Search in Project A returns ONLY Project A chunks, ranked by relevance
        search_a = await client.post(
            "/api/v1/search",
            json={
                "project_id": proj_a["id"],
                "query": "Qual o prazo de pagamento?",
                "top_k": 5,
            },
        )
        assert search_a.status_code == 200
        body_a = search_a.json()
        assert body_a["project_id"] == proj_a["id"]
        assert body_a["project_name"] == "Projeto Juridico"
        assert body_a["total"] == 2
        assert body_a["results"][0]["filename"] == "contrato.txt"
        assert body_a["results"][0]["relevance_score"] >= 0.99
        assert all(item["project_id"] == proj_a["id"] for item in body_a["results"])

        # Search in Project B never leaks Project A documents
        search_b = await client.post(
            "/api/v1/search",
            json={
                "project_id": proj_b["id"],
                "query": "Qual o prazo de pagamento?",
                "top_k": 5,
            },
        )
        assert search_b.status_code == 200
        body_b = search_b.json()
        assert body_b["total"] == 1
        assert body_b["results"][0]["filename"] == "clinica.txt"

        # Threshold + metadata filter + include_scores=False
        filtered = await client.post(
            "/api/v1/search",
            json={
                "project_id": proj_a["id"],
                "query": "criptografia de token",
                "top_k": 5,
                "score_threshold": 0.85,
                "filters": {"file_type": ".md"},
                "include_scores": False,
            },
        )
        assert filtered.status_code == 200
        f_body = filtered.json()
        assert f_body["total"] == 1
        assert f_body["results"][0]["filename"] == "seguranca.md"
        assert f_body["results"][0]["relevance_score"] is None

        # Filter by document_id
        by_doc = await client.post(
            "/api/v1/search",
            json={
                "project_id": proj_a["id"],
                "query": "criptografia",
                "filters": {"document_id": doc_fin["id"]},
            },
        )
        assert by_doc.status_code == 200
        assert [r["document_id"] for r in by_doc.json()["results"]] == [doc_fin["id"]]

        # Hybrid search endpoint returns structured 501 until a LexicalIndex is configured
        hybrid_res = await client.post(
            "/api/v1/search/hybrid",
            json={"project_id": proj_a["id"], "query": "pagamento"},
        )
        assert hybrid_res.status_code == 501
        assert hybrid_res.json()["error"]["code"] == "not_implemented"
    finally:
        await client.aclose()
        await lifespan_cm.__aexit__(None, None, None)
        await db.dispose()
