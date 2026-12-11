"""Integration tests for Etapa 2 foundation endpoints (Health, Projects, Collections)."""

from __future__ import annotations

from httpx import AsyncClient


async def test_health_and_readiness_endpoints(api_client: AsyncClient) -> None:
    health_res = await api_client.get("/health")
    assert health_res.status_code == 200
    body = health_res.json()
    assert body["status"] == "ok"
    assert body["environment"] == "test"
    assert "X-Request-ID" in health_res.headers

    ready_res = await api_client.get("/health/ready")
    assert ready_res.status_code == 200
    ready_body = ready_res.json()
    assert ready_body["status"] == "ready"
    assert ready_body["checks"] == {"database": True, "vector_store": True}


async def test_project_crud_and_dedicated_collection(api_client: AsyncClient) -> None:
    create_payload = {
        "name": "Contratos Comerciais",
        "description": "Base jurídica 2026",
        "chunking_strategy": "recursive",
        "chunking_config": {
            "chunk_size": 800,
            "chunk_overlap": 100,
            "min_chunk_size": 50,
            "separators": ["\n\n", "\n", ". ", " "],
        },
        "embedding_config": {
            "provider": "sentence_transformers",
            "model": "sentence-transformers/all-MiniLM-L6-v2",
        },
    }

    create_res = await api_client.post("/api/v1/projects", json=create_payload)
    assert create_res.status_code == 201
    created = create_res.json()
    project_id = created["id"]
    collection_name = created["collection_name"]

    assert created["name"] == "Contratos Comerciais"
    assert created["chunking_strategy"] == "recursive"
    assert created["chunking_config"]["chunk_size"] == 800
    assert created["embedding_config"]["provider"] == "sentence_transformers"
    assert created["document_count"] == 0

    # Duplicate project name must return 409 Conflict
    dup_res = await api_client.post("/api/v1/projects", json=create_payload)
    assert dup_res.status_code == 409
    assert dup_res.json()["error"]["code"] == "resource_conflict"

    # Dedicated Chroma collection must exist
    col_res = await api_client.get(f"/api/v1/collections/{collection_name}")
    assert col_res.status_code == 200
    assert col_res.json()["name"] == collection_name
    assert col_res.json()["metadata"]["chunking_strategy"] == "recursive"

    # List & Get project
    list_res = await api_client.get("/api/v1/projects")
    assert list_res.status_code == 200
    assert list_res.json()["total"] == 1

    get_res = await api_client.get(f"/api/v1/projects/{project_id}")
    assert get_res.status_code == 200
    assert get_res.json()["id"] == project_id

    # Delete project cascades to its dedicated vector collection
    del_res = await api_client.delete(f"/api/v1/projects/{project_id}")
    assert del_res.status_code == 204

    assert (await api_client.get(f"/api/v1/projects/{project_id}")).status_code == 404
    assert (await api_client.get(f"/api/v1/collections/{collection_name}")).status_code == 404


async def test_project_rejects_invalid_chunking_bounds(api_client: AsyncClient) -> None:
    bad_payload = {
        "name": "Projeto Invalido",
        "chunking_strategy": "fixed_size",
        "chunking_config": {
            "chunk_size": 200,
            "chunk_overlap": 250,
        },
    }
    res = await api_client.post("/api/v1/projects", json=bad_payload)
    assert res.status_code == 422
    assert res.json()["error"]["code"] == "request_validation_error"


async def test_direct_collection_endpoints(api_client: AsyncClient) -> None:
    create_res = await api_client.post(
        "/api/v1/collections",
        json={"name": "custom_infra_col", "metadata": {"owner": "external-service"}},
    )
    assert create_res.status_code == 201
    assert create_res.json()["name"] == "custom_infra_col"

    list_res = await api_client.get("/api/v1/collections")
    assert list_res.status_code == 200
    assert list_res.json()["total"] == 1

    del_res = await api_client.delete("/api/v1/collections/custom_infra_col")
    assert del_res.status_code == 204
    assert (await api_client.get("/api/v1/collections/custom_infra_col")).status_code == 404
