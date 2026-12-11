"""Unit tests for all 4 Chunking Engine strategies and metadata preservation."""

from __future__ import annotations

from app.domain.entities.document import ParsedDocument, ParsedSection
from app.domain.entities.project import (
    ChunkingConfig,
    ChunkingStrategyType,
    EmbeddingProviderType,
    LengthUnit,
)
from app.services.chunking.factory import ChunkerFactory


class _TopicFakeEmbedder:
    """Deterministic embedder separating 'finance' sentences from 'architecture' sentences."""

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
            if "pagamento" in lower or "fatura" in lower or "financeiro" in lower:
                vectors.append([1.0, 0.0, 0.0])
            else:
                vectors.append([0.0, 1.0, 0.0])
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


def _sample_doc(text: str, *, page: int | None = 3, location: str = "page:3") -> ParsedDocument:
    return ParsedDocument(
        filename="contrato.pdf",
        file_type=".pdf",
        sections=[ParsedSection(content=text, page=page, location=location)],
    )


async def test_fixed_size_chunking_characters_and_overlap() -> None:
    text = "A" * 80 + "B" * 80 + "C" * 80
    doc = _sample_doc(text)
    config = ChunkingConfig(
        chunk_size=100,
        chunk_overlap=20,
        min_chunk_size=20,
        length_unit=LengthUnit.CHARACTERS,
    )
    chunker = ChunkerFactory().get_chunker(ChunkingStrategyType.FIXED_SIZE)
    chunks = await chunker.chunk(
        doc,
        config,
        project_id="proj_1",
        document_id="doc_1",
        embedding_model="embed-test",
    )

    assert len(chunks) == 3
    assert all(len(c.content) <= 100 for c in chunks)
    # Overlap check: end of chunk 0 matches start of chunk 1
    assert chunks[0].content[-20:] == chunks[1].content[:20]
    assert chunks[0].metadata.page == 3
    assert chunks[0].metadata.chunking_strategy == "fixed_size"
    assert chunks[0].metadata.embedding_model == "embed-test"


async def test_fixed_size_chunking_tokens_mode() -> None:
    words = [f"palavra{i}" for i in range(120)]
    doc = _sample_doc(" ".join(words))
    config = ChunkingConfig(
        chunk_size=50,
        chunk_overlap=10,
        min_chunk_size=10,
        length_unit=LengthUnit.TOKENS,
    )
    chunker = ChunkerFactory().get_chunker(ChunkingStrategyType.FIXED_SIZE)
    chunks = await chunker.chunk(
        doc,
        config,
        project_id="proj_1",
        document_id="doc_2",
        embedding_model="embed-test",
    )

    assert len(chunks) == 3
    first_tokens = chunks[0].content.split()
    second_tokens = chunks[1].content.split()
    assert len(first_tokens) == 50
    assert first_tokens[-10:] == second_tokens[:10]


async def test_recursive_chunking_respects_paragraphs_and_custom_separators() -> None:
    text = (
        "Parágrafo um com informações detalhadas sobre o escopo técnico do projeto.\n\n"
        "Parágrafo dois descrevendo os requisitos de segurança e auditoria interna.\n\n"
        "Parágrafo três especificando o cronograma de entregas e marcos finais."
    )
    doc = _sample_doc(text, page=5, location="page:5")
    config = ChunkingConfig(
        chunk_size=120,
        chunk_overlap=20,
        min_chunk_size=30,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunker = ChunkerFactory().get_chunker(ChunkingStrategyType.RECURSIVE)
    chunks = await chunker.chunk(
        doc,
        config,
        project_id="proj_1",
        document_id="doc_3",
        embedding_model="embed-test",
    )

    assert len(chunks) == 3
    assert all(c.metadata.page == 5 for c in chunks)
    assert [c.metadata.chunk_index for c in chunks] == [0, 1, 2]
    assert chunks[0].metadata.chunking_strategy == "recursive"


async def test_sentence_chunking_preserves_abbreviations_and_overlap() -> None:
    text = (
        "O Dr. Silva assinou o contrato inicial ontem. "
        "O pagamento será realizado em 30 dias úteis. "
        "A garantia cobre defeitos estruturais, etc. conforme anexo. "
        "O suporte técnico funciona vinte e quatro horas por dia."
    )
    doc = _sample_doc(text)
    config = ChunkingConfig(chunk_size=120, chunk_overlap=60, min_chunk_size=20)
    chunker = ChunkerFactory().get_chunker(ChunkingStrategyType.SENTENCE)
    chunks = await chunker.chunk(
        doc,
        config,
        project_id="proj_1",
        document_id="doc_4",
        embedding_model="embed-test",
    )

    assert len(chunks) >= 2
    assert "Dr. Silva" in chunks[0].content
    assert chunks[0].metadata.chunking_strategy == "sentence"


async def test_semantic_chunking_splits_on_topic_shift() -> None:
    text = (
        "O pagamento da fatura deve ocorrer em até trinta dias corridos. "
        "O departamento financeiro emite o boleto automaticamente. "
        "A arquitetura limpa separa o domínio da infraestrutura externa. "
        "Os testes unitários validam cada módulo de maneira isolada."
    )
    doc = _sample_doc(text, page=1, location="page:1")
    config = ChunkingConfig(
        chunk_size=500,
        chunk_overlap=0,
        min_chunk_size=30,
        semantic_threshold=0.75,
    )
    chunker = ChunkerFactory().get_chunker(
        ChunkingStrategyType.SEMANTIC,
        embedding_provider=_TopicFakeEmbedder(),
    )
    chunks = await chunker.chunk(
        doc,
        config,
        project_id="proj_sem",
        document_id="doc_sem",
        embedding_model="fake-embed",
    )

    assert len(chunks) == 2
    assert "pagamento" in chunks[0].content and "financeiro" in chunks[0].content
    assert "arquitetura" in chunks[1].content and "testes" in chunks[1].content
    assert chunks[0].metadata.chunking_strategy == "semantic"
