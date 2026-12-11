"""Unit tests for RetrievalService, Reranker extension, and HybridRetriever (RRF)."""

from __future__ import annotations

from typing import Any

import pytest

from app.core.exceptions import (
    EmbeddingDimensionMismatchError,
    NotImplementedFeatureError,
    ResourceNotFoundError,
)
from app.domain.entities.chunk import Chunk, ChunkMetadata, RetrievedChunk
from app.domain.entities.project import (
    ChunkingConfig,
    ChunkingStrategyType,
    EmbeddingConfig,
    EmbeddingProviderType,
    Project,
)
from app.domain.entities.retrieval import SearchFilter, SearchQuery
from app.infrastructure.embeddings.factory import EmbeddingProviderFactory
from app.infrastructure.vector_stores.chroma_store import ChromaVectorStore
from app.services.retrieval.hybrid import HybridRetriever, fuse_rankings_rrf
from app.services.retrieval.retrieval_service import RetrievalService


class _InMemoryProjectRepo:
    def __init__(self, projects: list[Project]) -> None:
        self._projects = {p.id: p for p in projects}

    async def create(self, project: Project) -> Project:
        self._projects[project.id] = project
        return project

    async def get_by_id(self, project_id: str) -> Project | None:
        return self._projects.get(project_id)

    async def get_by_name(self, name: str) -> Project | None:
        return next((p for p in self._projects.values() if p.name == name), None)

    async def list_all(self) -> list[Project]:
        return list(self._projects.values())

    async def update_embedding_dimension(self, project_id: str, dimension: int) -> Project:
        project = self._projects[project_id]
        project.embedding_config.dimension = dimension
        return project

    async def delete(self, project_id: str) -> bool:
        return self._projects.pop(project_id, None) is not None


class _TopicEmbedder:
    provider_type = EmbeddingProviderType.SENTENCE_TRANSFORMERS

    def __init__(self, dimension: int = 3) -> None:
        self._dim = dimension

    async def embed_texts(
        self,
        texts: list[str],
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        batch_size: int = 32,
    ) -> list[list[float]]:
        result: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            if self._dim != 3:
                result.append([1.0] * self._dim)
            elif "pagamento" in lower or "fatura" in lower:
                result.append([1.0, 0.0, 0.0])
            elif "multa" in lower:
                result.append([0.7, 0.7, 0.0])
            else:
                result.append([0.0, 0.0, 1.0])
        return result

    async def embed_query(
        self,
        query: str,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> list[float]:
        return (await self.embed_texts([query], model))[0]


def _make_chunk(
    chunk_id: str,
    document_id: str,
    project_id: str,
    content: str,
    idx: int,
    file_type: str = ".pdf",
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
            chunk_index=idx,
            page=1,
            location="page:1",
            chunking_strategy="recursive",
            embedding_model="topic-embed-v1",
        ),
    )


async def test_retrieval_service_returns_ranked_chunks_with_threshold_and_filters(
    vector_store: ChromaVectorStore,
) -> None:
    project = Project(
        id="proj_ret",
        name="Contratos",
        chunking_strategy=ChunkingStrategyType.RECURSIVE,
        chunking_config=ChunkingConfig(),
        embedding_config=EmbeddingConfig(
            provider=EmbeddingProviderType.SENTENCE_TRANSFORMERS,
            model="topic-embed-v1",
            dimension=3,
        ),
        collection_name="proj_ret",
    )
    await vector_store.create_collection("proj_ret")

    chunks = [
        _make_chunk("c1", "doc_1", "proj_ret", "O prazo de pagamento é 30 dias.", 0, ".pdf"),
        _make_chunk("c2", "doc_1", "proj_ret", "A multa por atraso é de 2%.", 1, ".pdf"),
        _make_chunk("c3", "doc_2", "proj_ret", "Manual de arquitetura limpa.", 0, ".md"),
    ]
    embedder = _TopicEmbedder()
    vectors = await embedder.embed_texts([c.content for c in chunks], model="topic-embed-v1")
    await vector_store.upsert_chunks("proj_ret", chunks, vectors)

    service = RetrievalService(
        project_repo=_InMemoryProjectRepo([project]),
        vector_store=vector_store,
        embedding_factory=EmbeddingProviderFactory(
            {EmbeddingProviderType.SENTENCE_TRANSFORMERS: embedder}
        ),
    )

    res = await service.retrieve(
        SearchQuery(project_id="proj_ret", query="Qual o prazo de pagamento?", top_k=3)
    )
    assert res.total_found == 3
    assert res.results[0].chunk.id == "c1"
    assert res.results[0].relevance_score >= 0.99

    # Threshold excludes unrelated architecture chunk
    strict = await service.retrieve(
        SearchQuery(
            project_id="proj_ret",
            query="pagamento",
            top_k=3,
            score_threshold=0.8,
        )
    )
    assert [r.chunk.id for r in strict.results] == ["c1"]

    # Metadata filter isolates .md file
    filtered = await service.retrieve(
        SearchQuery(
            project_id="proj_ret",
            query="pagamento",
            top_k=3,
            filters=SearchFilter(file_type="md"),
        )
    )
    assert [r.chunk.id for r in filtered.results] == ["c3"]


async def test_retrieval_service_validates_project_existence_and_dimension(
    vector_store: ChromaVectorStore,
) -> None:
    project = Project(
        id="proj_dim",
        name="DimFixa",
        chunking_strategy=ChunkingStrategyType.FIXED_SIZE,
        chunking_config=ChunkingConfig(),
        embedding_config=EmbeddingConfig(
            provider=EmbeddingProviderType.SENTENCE_TRANSFORMERS,
            model="test",
            dimension=3,
        ),
        collection_name="proj_dim",
    )
    await vector_store.create_collection("proj_dim")

    service = RetrievalService(
        project_repo=_InMemoryProjectRepo([project]),
        vector_store=vector_store,
        embedding_factory=EmbeddingProviderFactory(
            {EmbeddingProviderType.SENTENCE_TRANSFORMERS: _TopicEmbedder(dimension=6)}
        ),
    )

    with pytest.raises(ResourceNotFoundError):
        await service.retrieve(SearchQuery(project_id="proj_missing", query="teste"))

    with pytest.raises(EmbeddingDimensionMismatchError):
        await service.retrieve(SearchQuery(project_id="proj_dim", query="teste"))


async def test_retrieval_service_supports_pluggable_reranker(
    vector_store: ChromaVectorStore,
) -> None:
    class _BoostKeywordReranker:
        async def rerank(
            self,
            query_text: str,
            candidates: list[RetrievedChunk],
            top_k: int,
        ) -> list[RetrievedChunk]:
            reranked = [
                RetrievedChunk(
                    chunk=item.chunk,
                    relevance_score=0.99 if "multa" in item.chunk.content.lower() else 0.4,
                )
                for item in candidates
            ]
            reranked.sort(key=lambda r: r.relevance_score, reverse=True)
            return reranked[:top_k]

    project = Project(
        id="proj_rr",
        name="Rerank",
        chunking_strategy=ChunkingStrategyType.RECURSIVE,
        chunking_config=ChunkingConfig(),
        embedding_config=EmbeddingConfig(
            provider=EmbeddingProviderType.SENTENCE_TRANSFORMERS,
            model="topic-embed-v1",
            dimension=3,
        ),
        collection_name="proj_rr",
    )
    await vector_store.create_collection("proj_rr")
    chunks = [
        _make_chunk("c1", "doc_1", "proj_rr", "Prazo de pagamento 30 dias.", 0),
        _make_chunk("c2", "doc_1", "proj_rr", "Multa contratual aplicavel.", 1),
    ]
    embedder = _TopicEmbedder()
    await vector_store.upsert_chunks(
        "proj_rr",
        chunks,
        await embedder.embed_texts([c.content for c in chunks], model="topic-embed-v1"),
    )

    service = RetrievalService(
        project_repo=_InMemoryProjectRepo([project]),
        vector_store=vector_store,
        embedding_factory=EmbeddingProviderFactory(
            {EmbeddingProviderType.SENTENCE_TRANSFORMERS: embedder}
        ),
        reranker=_BoostKeywordReranker(),
    )
    res = await service.retrieve(SearchQuery(project_id="proj_rr", query="pagamento", top_k=2))
    assert res.results[0].chunk.id == "c2"
    assert res.results[0].relevance_score == 0.99


async def test_hybrid_retriever_rrf_and_unconfigured_501(
    vector_store: ChromaVectorStore,
) -> None:
    project = Project(
        id="proj_hyb",
        name="Hybrid",
        chunking_strategy=ChunkingStrategyType.RECURSIVE,
        chunking_config=ChunkingConfig(),
        embedding_config=EmbeddingConfig(
            provider=EmbeddingProviderType.SENTENCE_TRANSFORMERS,
            model="topic-embed-v1",
            dimension=3,
        ),
        collection_name="proj_hyb",
    )
    await vector_store.create_collection("proj_hyb")
    c1 = _make_chunk("c1", "doc_1", "proj_hyb", "Prazo de pagamento 30 dias.", 0)
    c2 = _make_chunk("c2", "doc_1", "proj_hyb", "Codigo fiscal CFOP 5102.", 1)
    embedder = _TopicEmbedder()
    await vector_store.upsert_chunks(
        "proj_hyb",
        [c1, c2],
        await embedder.embed_texts([c1.content, c2.content], model="topic-embed-v1"),
    )

    repo = _InMemoryProjectRepo([project])
    vec_service = RetrievalService(
        project_repo=repo,
        vector_store=vector_store,
        embedding_factory=EmbeddingProviderFactory(
            {EmbeddingProviderType.SENTENCE_TRANSFORMERS: embedder}
        ),
    )

    # Without a LexicalIndex, hybrid search raises 501 NotImplementedFeatureError
    unconfigured = HybridRetriever(project_repo=repo, vector_retriever=vec_service)
    with pytest.raises(NotImplementedFeatureError):
        await unconfigured.retrieve_hybrid(SearchQuery(project_id="proj_hyb", query="CFOP 5102"))

    # With a LexicalIndex plugged in, RRF combines dense + lexical rankings
    class _FakeLexicalIndex:
        async def search(
            self,
            collection_name: str,
            query_text: str,
            top_k: int = 10,
            filters: dict[str, Any] | None = None,
        ) -> list[RetrievedChunk]:
            return [RetrievedChunk(chunk=c2, relevance_score=1.0)]

    configured = HybridRetriever(
        project_repo=repo,
        vector_retriever=vec_service,
        lexical_index=_FakeLexicalIndex(),
    )
    hybrid_res = await configured.retrieve_hybrid(
        SearchQuery(project_id="proj_hyb", query="CFOP 5102", top_k=2),
        vector_weight=0.4,
        lexical_weight=0.6,
    )
    assert hybrid_res.total_found == 2
    assert hybrid_res.results[0].chunk.id == "c2"

    # Direct unit test of RRF fusion ordering when both sources agree on c2
    fused = fuse_rankings_rrf(
        vector_results=[
            RetrievedChunk(chunk=c1, relevance_score=0.9),
            RetrievedChunk(chunk=c2, relevance_score=0.8),
        ],
        lexical_results=[RetrievedChunk(chunk=c2, relevance_score=1.0)],
        vector_weight=0.5,
        lexical_weight=0.5,
        top_k=2,
    )
    assert fused[0].chunk.id == "c2"
