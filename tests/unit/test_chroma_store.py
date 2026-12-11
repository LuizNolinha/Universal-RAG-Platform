"""Unit tests for ChromaVectorStore adapter (ephemeral in-memory backend)."""

from __future__ import annotations

import pytest

from app.core.exceptions import ResourceConflictError, ResourceNotFoundError
from app.domain.entities.chunk import Chunk, ChunkMetadata
from app.infrastructure.vector_stores.chroma_store import ChromaVectorStore


def _make_chunk(
    *,
    chunk_id: str,
    document_id: str,
    project_id: str,
    content: str,
    chunk_index: int,
    file_type: str = ".pdf",
    page: int | None = 1,
) -> Chunk:
    return Chunk(
        id=chunk_id,
        content=content,
        metadata=ChunkMetadata(
            document_id=document_id,
            project_id=project_id,
            chunk_id=chunk_id,
            filename=f"{document_id}{file_type}",
            file_type=file_type,
            chunk_index=chunk_index,
            page=page,
            location=f"page:{page}" if page else None,
            chunking_strategy="recursive",
            embedding_model="test-embed-v1",
        ),
    )


async def test_collection_lifecycle(vector_store: ChromaVectorStore) -> None:
    created = await vector_store.create_collection("proj_alpha", metadata={"project_id": "alpha"})
    assert created.name == "proj_alpha"
    assert created.vector_count == 0
    assert created.metadata["hnsw:space"] == "cosine"

    with pytest.raises(ResourceConflictError):
        await vector_store.create_collection("proj_alpha")

    listed = await vector_store.list_collections()
    assert [c.name for c in listed] == ["proj_alpha"]

    fetched = await vector_store.get_collection("proj_alpha")
    assert fetched is not None
    assert fetched.name == "proj_alpha"

    await vector_store.delete_collection("proj_alpha")
    assert await vector_store.get_collection("proj_alpha") is None

    with pytest.raises(ResourceNotFoundError):
        await vector_store.delete_collection("proj_alpha")


async def test_upsert_search_filter_threshold_and_delete(
    vector_store: ChromaVectorStore,
) -> None:
    await vector_store.create_collection("proj_search")

    chunks = [
        _make_chunk(
            chunk_id="c1",
            document_id="doc_1",
            project_id="proj_search",
            content="Prazo de pagamento é 30 dias.",
            chunk_index=0,
            file_type=".pdf",
            page=2,
        ),
        _make_chunk(
            chunk_id="c2",
            document_id="doc_1",
            project_id="proj_search",
            content="Multa contratual de 2 por cento.",
            chunk_index=1,
            file_type=".pdf",
            page=3,
        ),
        _make_chunk(
            chunk_id="c3",
            document_id="doc_2",
            project_id="proj_search",
            content="Manual de arquitetura de software.",
            chunk_index=0,
            file_type=".md",
            page=None,
        ),
    ]
    embeddings = [
        [1.0, 0.0, 0.0],
        [0.8, 0.2, 0.0],
        [0.0, 0.0, 1.0],
    ]

    await vector_store.upsert_chunks("proj_search", chunks, embeddings)

    doc1_chunks = await vector_store.get_chunks_by_document("proj_search", "doc_1")
    assert [c.id for c in doc1_chunks] == ["c1", "c2"]
    assert doc1_chunks[0].metadata.page == 2

    # Similarity search ordered by cosine similarity
    results = await vector_store.similarity_search(
        "proj_search",
        query_embedding=[1.0, 0.0, 0.0],
        top_k=3,
    )
    assert len(results) == 3
    assert results[0].chunk.id == "c1"
    assert results[0].relevance_score >= results[1].relevance_score >= results[2].relevance_score

    # Threshold filters out orthogonal vector c3
    high_conf = await vector_store.similarity_search(
        "proj_search",
        query_embedding=[1.0, 0.0, 0.0],
        top_k=3,
        score_threshold=0.9,
    )
    assert all(r.relevance_score >= 0.9 for r in high_conf)
    assert "c3" not in [r.chunk.id for r in high_conf]

    # Metadata filter
    filtered = await vector_store.similarity_search(
        "proj_search",
        query_embedding=[1.0, 0.0, 0.0],
        top_k=3,
        filters={"document_id": "doc_2", "file_type": ".md"},
    )
    assert len(filtered) == 1
    assert filtered[0].chunk.id == "c3"

    # Delete by document
    deleted_count = await vector_store.delete_by_document("proj_search", "doc_1")
    assert deleted_count == 2
    assert await vector_store.get_chunks_by_document("proj_search", "doc_1") == []
    assert await vector_store.health_check() is True
