# Universal RAG Platform

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Async%20REST-009688?style=flat-square&logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-FF6F00?style=flat-square)
![Docker](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED?style=flat-square&logo=docker&logoColor=white)
![Architecture](https://img.shields.io/badge/Architecture-Clean%20%26%20Hexagonal-6366F1?style=flat-square)
![Tests](https://img.shields.io/badge/Tests-64%20Passing%20%7C%2087%25%20Cov-22C55E?style=flat-square)
![Zero Frameworks](https://img.shields.io/badge/RAG%20Core-100%25%20From%20Scratch-0EA5E9?style=flat-square)

**Plataforma completa, modular e agnóstica de RAG (Retrieval-Augmented Generation)** projetada e implementada **do zero** — sem acoplamento a frameworks monolíticos como LangChain ou LlamaIndex — unindo **Engenharia de IA aplicada**, **Clean Architecture**, **Segurança para LLMs** e **Infraestrutura Dockerizada**.

A aplicação funciona tanto como **serviço pronto com interface web própria** (`http://localhost:8000/`) quanto como **infraestrutura de RAG via API REST** para integração com outros sistemas.

---

## Para que serve?

Empresas e desenvolvedores frequentemente precisam consultar grandes volumes de documentos heterogêneos (contratos em PDF, planilhas Excel, manuais em Markdown, relatórios DOCX, JSON, CSV, HTML) com respostas auditáveis — sem ficar presos a um único fornecedor de IA ou pagar tokens desnecessários quando só precisam de busca semântica.

A **Universal RAG Platform** resolve isso através de um fluxo estruturado por **Projetos**:

1. **Criação de Projetos com Configuração Fixa**: o usuário cria um Projeto definindo nome, **estratégia de chunking fixa** (`Fixed Size`, `Recursive`, `Sentence` ou `Semantic`) e **modelo de embedding** (`Sentence Transformers` local, `Ollama` local ou `OpenAI`). Todo arquivo enviado àquele projeto sempre respeita essas regras, garantindo integridade matemática na coleção vetorial.
2. **Ingestão Multi-Formato e Rastreável**: 8 parsers especializados extraem texto preservando localização exata de origem (página do PDF, aba do XLSX, tabela do DOCX, título do Markdown, caminho JSON).
3. **Busca Semântica Direta (Sem IA / Custo Zero de LLM)**: permite consultar diretamente o banco vetorial (ChromaDB) selecionando o Projeto alvo, com `Top K`, threshold de similaridade e filtros por metadados.
4. **Consultas RAG Fundamentadas (Com Qualquer LLM)**: alterna livremente por requisição entre **OpenAI**, **Anthropic (Claude)**, **Google Gemini** (incluindo modelos *thinking*), **Ollama (100% local)** ou **qualquer endpoint OpenAI-Compatible** (vLLM, LM Studio, OpenRouter, Groq, DeepSeek), entregando respostas com **citações verificadas pela aplicação**.

---

## Conceitos de IA & Engenharia de LLMs Aplicados

Este projeto foi desenhado para demonstrar domínio prático de **conceitos reais de produção em sistemas de IA generativa**:

| Conceito de IA | Como foi implementado neste projeto |
| :--- | :--- |
| **RAG End-to-End sem Caixa-Preta** | Pipeline completo (`Parse → Chunk → Embed → Vector Index → Retrieve → Prompt Grounding → Generate → Citation Validation`) implementado diretamente sobre interfaces Python (`Protocol`), sem abstrações opacas de terceiros. |
| **4 Estratégias de Chunking (incluindo *Semantic Chunking*)** | Implementação própria de **Fixed Size** (caracteres ou tokens), **Recursive** (separadores hierárquicos), **Sentence** (tolerante a abreviações) e **Semantic Chunking** (calcula embeddings por sentença e cria fronteiras de corte em quedas de similaridade de cosseno). |
| **Isolamento de Espaço Vetorial & *Dimension Pinning*** | Cada Projeto mapeia 1:1 para uma coleção dedicada no ChromaDB (`hnsw:space: cosine`). Na primeira ingestão, a dimensão do modelo de embedding é fixada no Projeto — bloqueando estruturalmente qualquer tentativa de misturar vetores de modelos incompatíveis na mesma coleção. |
| **Desacoplamento Embedding × Retrieval × LLM** | Embeddings, Recuperação e Geração são camadas 100% independentes: é possível indexar localmente com `Sentence Transformers` ou `Ollama`, fazer busca semântica sem IA em milissegundos, e gerar respostas usando Claude, Gemini ou GPT. |
| **Busca Híbrida (*Reciprocal Rank Fusion — RRF*) & *Reranking*** | Camada de Retrieval equipada com **over-fetching + contrato `Reranker`** (para Cross-Encoders) e algoritmo **Weighted RRF** pronto para fundir scores de busca vetorial densa com busca lexical (**BM25**). |
| **Grounding & Validação Determinística de Citações** | O LLM nunca gera `document_id`, `chunk_id` ou número de página diretamente (eliminando alucinação de referências). Ele cita apenas marcadores simbólicos (`[S1]`, `[S2]`), e o `CitationValidator` valida, remove tags fabricadas (`[S99]`) e reconstrói as citações exclusivamente a partir dos chunks reais retornados do ChromaDB. |
| **Defesa contra *Prompt Injection* Indireto** | Conteúdo extraído de documentos é tratado como dado não confiável encapsulado em `<untrusted_document_context>`, com **sanitização de escape de delimitadores** (bloqueando tentativas de fechar a tag dentro de PDFs/TXTs maliciosos) e prompt de sistema imutável. |
| ***Safe Short-Circuit* & *Context Budgeting*** | Quando nenhum chunk atinge o threshold mínimo de relevância, o `RAGEngine` interrompe o fluxo antes de acionar o LLM (zero custo e zero alucinação). Além disso, respeita orçamento de contexto (`max_context_chars`) e suporta modelos *thinking* do Gemini filtrando partes internas (`thought: true`). |

---

## Habilidades & Complexidade Demonstradas

### Números e Escopo do Sistema
- **8 Parsers nativos extensíveis** (`PDF`, `TXT`, `Markdown`, `DOCX`, `CSV`, `JSON`, `HTML`, `XLSX`) + ponto de extensão `BinaryMediaProcessor` para OCR/Multimodal.
- **4 Estratégias de Chunking** independentes e configuráveis por Projeto.
- **3 Provedores de Embeddings** (`OpenAI`, `Ollama`, `Sentence Transformers`) com *batching*, *exponential backoff* e validação numérica/dimensional.
- **5 Adaptadores de LLM** (`OpenAI`, `Anthropic`, `Google Gemini`, `Ollama`, `OpenAI-Compatible`) via cliente HTTP assíncrono único (`httpx`).
- **20+ Endpoints REST** versionados (`/api/v1`) + **Frontend Web SPA zero-build** integrado em `/`.
- **64 testes automatizados** (unitários e de integração, rodando **100% offline** com `respx`, SQLite isolado e ChromaDB em memória), **87% de cobertura**, **0 erros no `ruff`** e **0 erros de tipagem estática no `mypy`** em 117 arquivos.

### Competências Técnicas Aplicadas
- **Arquitetura de Software**: Clean Architecture, Hexagonal Architecture (*Ports & Adapters* com `typing.Protocol`), SOLID (SRP, OCP via *Registry/Factory*, DIP com Injeção de Dependências) e Application Factory no FastAPI.
- **Sistemas Distribuídos & Persistência Híbrida**: sincronização entre metadados transacionais em **SQLAlchemy 2.0 Async** (`aiosqlite`, pronto para PostgreSQL) e índice vetorial em **ChromaDB**, com **transação compensatória (Saga)** na criação de projetos, máquina de estados (`PENDING → PROCESSING → COMPLETED | FAILED`), reprocessamento idempotente e processamento assíncrono seguro em background (`202 Accepted` com sessão isolada).
- **Performance Assíncrona**: operações bloqueantes (ChromaDB, parsing de PDF/DOCX/XLSX e inferência CPU do Sentence Transformers) isoladas em thread pool (`asyncio.to_thread`) para manter o event loop do FastAPI livre.
- **Segurança & DevSecOps**: proteção contra *Path Traversal* (`Path.resolve()` + contenção), sanitização de nomes de arquivos, credenciais protegidas via `pydantic.SecretStr` (nunca persistidas em banco e nunca enviadas na URL), redação automática de tokens/API keys nos logs JSON (`structlog`), proteção XSS no frontend e Dockerfile multi-stage com usuário não-root.

---

## Arquitetura

```mermaid
flowchart TB
    UI["Frontend Web (/)"] --> API["FastAPI REST API (/api/v1)"]
    EXT["Sistemas Externos"] --> API

    subgraph Services["Camada de Serviços (Casos de Uso)"]
        PS["ProjectService"]
        IS["IngestionService"]
        CE["Chunking Engine (4 estratégias)"]
        RS["RetrievalService (Sem LLM)"]
        RAG["RAGEngine (Grounding + Citações)"]
    end

    API --> PS
    API --> IS
    API --> RS
    API --> RAG
    IS --> CE
    RAG --> RS

    subgraph Domain["Domínio (Entidades & Protocols/Ports)"]
        P["DocumentParser | ChunkingStrategy | EmbeddingProvider | VectorStore | LLMProvider | Repositories"]
    end

    Services --> Domain

    subgraph Infra["Infraestrutura (Adapters)"]
        PARSERS["8 Parsers (PDF, TXT, MD, DOCX, CSV, JSON, HTML, XLSX)"]
        EMB["Embeddings (OpenAI, Ollama, SentenceTransformers)"]
        VS["ChromaVectorStore"]
        LLM["LLM Gateway (OpenAI, Anthropic, Gemini, Ollama, OpenAI-Compat)"]
        DB["SQLite/SQLAlchemy + LocalFileStorage"]
    end

    Infra -.implementa.-> Domain
```

### Estrutura de Diretórios

```text
app/
├── main.py                      # Application Factory, lifespan, middlewares e static frontend
├── core/                        # Config por ambiente, exceções centralizadas, structlog seguro, security
├── domain/
│   ├── entities/                # Project, Document, Chunk, Collection, Retrieval, LLM, RAG
│   └── interfaces/              # Ports (Protocols): Parser, Chunker, Embedder, VectorStore, Retriever, LLM
├── infrastructure/
│   ├── parsers/                 # ParserRegistry + 8 parsers + BinaryMediaProcessor (extensão OCR)
│   ├── embeddings/              # OpenAI, Ollama, SentenceTransformers + batching/retry/validação
│   ├── vector_stores/           # ChromaVectorStore (http, persistent, ephemeral)
│   ├── llm_providers/           # OpenAI, Anthropic, Gemini, Ollama, OpenAI-Compatible
│   └── persistence/             # SQLAlchemy 2.0 Async, ORM, Repositories, LocalFileStorage
├── services/
│   ├── project_service.py       # Ciclo de vida de Projetos com transação compensatória
│   ├── ingestion/               # Pipeline Parse → Chunk → Embed → Upsert + reprocessamento
│   ├── chunking/                # Fixed Size, Recursive, Sentence e Semantic Chunking
│   ├── retrieval/               # RetrievalService (sem LLM) + HybridRetriever (RRF)
│   └── rag/                     # PromptBuilder anti-injection, CitationValidator e RAGEngine
└── api/
    ├── dependencies.py          # Injeção de dependências FastAPI
    ├── schemas/                 # Schemas Pydantic separados para Request e Response
    └── v1/endpoints/            # Projects, Documents, Collections, Search, RAG, Providers, Health
frontend/                        # Interface Web SPA (HTML/CSS/ES Modules) servida em /
tests/                           # 64 testes unitários e de integração (100% offline)
docker/                          # Dockerfile multi-stage (CPU-only opcional + non-root user)
```

---

## Stack Tecnológica

- **Linguagem & Web**: Python `3.12+`, FastAPI, Uvicorn, Pydantic v2 (`pydantic-settings`)
- **Vector Store**: ChromaDB (distância de cosseno normalizada em `[0, 1]`)
- **Persistência**: SQLAlchemy 2.0 Async + `aiosqlite` (compatível com PostgreSQL via `DATABASE_URL`)
- **Comunicação Externa**: `httpx` assíncrono (sem conflitos entre SDKs proprietários)
- **Processamento de Documentos**: `pypdf`, `python-docx`, `beautifulsoup4`, `lxml`, `openpyxl`, `charset-normalizer`
- **Embeddings Locais**: `sentence-transformers` (PyTorch CPU-only opcional)
- **Observabilidade**: `structlog` (JSON estruturado + redação de segredos)
- **Infraestrutura**: Docker + Docker Compose (`base`, `dev`, `prod`, perfil opcional `ollama`)
- **Qualidade**: `pytest`, `pytest-asyncio`, `pytest-cov`, `respx`, `ruff`, `mypy`

---

## Pré-requisitos

- **Execução local**: Python `3.12+`
- **Execução containerizada**: Docker `24+` e Docker Compose v2

---

## Instalação Local

```bash
# 1. Crie e ative o ambiente virtual
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

# 2. Instale a aplicação + ferramentas de desenvolvimento
pip install -e ".[dev]"

# 3. (Opcional) Instale Sentence Transformers (CPU-only) para embeddings 100% locais
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch
pip install -e ".[local-embeddings]"

# 4. Configure variáveis de ambiente (opcional — já possui defaults locais funcionais)
cp .env.example .env

# 5. Inicie o servidor (SQLite + ChromaDB persistente em ./data/)
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Acesse no navegador:
- **Interface Web (Frontend)**: http://127.0.0.1:8000/
- **Documentação Interativa (Swagger UI)**: http://127.0.0.1:8000/docs
- **Healthcheck / Readiness**: http://127.0.0.1:8000/health e http://127.0.0.1:8000/health/ready

---

## Execução com Docker Compose

O **Ollama é opcional** (perfil separado `ollama`). Usuários que utilizam APIs externas não precisam executá-lo.

```bash
# Desenvolvimento (com hot-reload)
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build

# Produção (múltiplos workers, sem Ollama)
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build

# Produção + Ollama local (perfil opcional)
docker compose -f docker-compose.yml -f docker-compose.prod.yml --profile ollama up -d --build

# Incluindo Sentence Transformers (CPU-only) no build da imagem
INSTALL_LOCAL_EMBEDDINGS=true docker compose up -d --build
```

---

## Configuração dos Provedores

Credenciais **nunca** são armazenadas no banco de dados nem gravadas em logs (protegidas por `SecretStr` e redigidas automaticamente no `structlog`).

| Provedor LLM | `provider` | Autenticação | Observações |
| :--- | :--- | :--- | :--- |
| **OpenAI** | `openai` | `api_key` ou header `X-Provider-API-Key` | Endpoint padrão `https://api.openai.com/v1` |
| **Anthropic** | `anthropic` | `api_key` (`x-api-key`) | Envia `anthropic-version: 2023-06-01` e campo `system` dedicado |
| **Google Gemini** | `gemini` | `api_key` (`x-goog-api-key` em header) | Suporte a modelos *thinking*; nunca expõe chave na URL |
| **Ollama** | `ollama` | Não requer chave | Execução 100% local (`OLLAMA_BASE_URL`) |
| **OpenAI-Compatible** | `openai_compatible` | `api_key` opcional + `base_url` obrigatória | Compatível com vLLM, LM Studio, OpenRouter, Groq, DeepSeek |

Para **Embeddings OpenAI**, informe a chave no cabeçalho `X-Embedding-API-Key` nas chamadas de upload, reprocessamento, busca ou RAG (ou via variável de ambiente `OPENAI_API_KEY`).

---

## Configuração do Ollama (Modelos Locais)

```bash
# 1. Suba os containers ativando o perfil opcional do Ollama
docker compose --profile ollama up -d

# 2. Baixe um modelo de embeddings e um LLM local
docker exec -it universal-rag-ollama ollama pull nomic-embed-text
docker exec -it universal-rag-ollama ollama pull llama3.2

# 3. Liste os modelos disponíveis pela API
curl "http://localhost:8000/api/v1/providers/available-models?provider=ollama"

# 4. Teste a conexão
curl -X POST http://localhost:8000/api/v1/providers/test-connection \
  -H "Content-Type: application/json" \
  -d '{"provider": "ollama", "model": "llama3.2"}'
```

---

## Exemplos de Requisições e Respostas

### 1. Criar um Projeto (fixando estratégia de chunking e modelo de embedding)

```bash
curl -X POST http://localhost:8000/api/v1/projects \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Contratos 2026",
    "description": "Base de contratos comerciais",
    "chunking_strategy": "recursive",
    "chunking_config": {
      "chunk_size": 1000,
      "chunk_overlap": 200,
      "min_chunk_size": 50
    },
    "embedding_config": {
      "provider": "sentence_transformers",
      "model": "sentence-transformers/all-MiniLM-L6-v2"
    }
  }'
```

### 2. Upload de Documento (usa automaticamente o chunking fixo do Projeto)

```bash
curl -X POST "http://localhost:8000/api/v1/documents/upload" \
  -F "project_id=proj_9f3c2a1b4d5e" \
  -F "file=@./contrato.pdf"
```
*(Adicione `?async_processing=true` para processamento assíncrono em background com retorno `202 Accepted`.)*

### 3. Busca Vetorial Direta Sem IA (`POST /api/v1/search`)

```bash
curl -X POST http://localhost:8000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{
    "project_id": "proj_9f3c2a1b4d5e",
    "query": "Qual é o prazo de pagamento?",
    "top_k": 3,
    "score_threshold": 0.4,
    "filters": { "file_type": ".pdf" },
    "include_scores": true
  }'
```

**Resposta (`200 OK`):**
```json
{
  "project_id": "proj_9f3c2a1b4d5e",
  "project_name": "Contratos 2026",
  "query": "Qual é o prazo de pagamento?",
  "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
  "total": 1,
  "search_time_ms": 24.5,
  "results": [
    {
      "chunk_id": "doc_a1b2c3d4e5f6_chunk_3",
      "document_id": "doc_a1b2c3d4e5f6",
      "project_id": "proj_9f3c2a1b4d5e",
      "filename": "contrato.pdf",
      "file_type": ".pdf",
      "chunk_index": 3,
      "page": 4,
      "location": "page:4",
      "chunking_strategy": "recursive",
      "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
      "processed_at": "2026-12-10T18:01:02Z",
      "content": "O pagamento deverá ser realizado em até 30 dias após a emissão da nota fiscal.",
      "relevance_score": 0.92
    }
  ]
}
```

### 4. Consulta RAG Fundamentada com Citações (`POST /api/v1/rag/query`)

```bash
curl -X POST http://localhost:8000/api/v1/rag/query \
  -H "Content-Type: application/json" \
  -d '{
    "project_id": "proj_9f3c2a1b4d5e",
    "question": "Qual o prazo de pagamento estabelecido no contrato?",
    "top_k": 3,
    "score_threshold": 0.4,
    "llm": {
      "provider": "gemini",
      "model": "gemini-2.0-flash",
      "api_key": "sua-chave-aqui",
      "temperature": 0.1
    }
  }'
```

**Resposta (`200 OK`):**
```json
{
  "answer": "O prazo de pagamento estabelecido no documento é de 30 dias após a emissão da nota fiscal [S1].",
  "citations": [
    {
      "source_id": "S1",
      "document_id": "doc_a1b2c3d4e5f6",
      "filename": "contrato.pdf",
      "chunk_id": "doc_a1b2c3d4e5f6_chunk_3",
      "page": 4,
      "location": "page:4",
      "content": "O pagamento deverá ser realizado em até 30 dias após a emissão da nota fiscal.",
      "relevance_score": 0.92
    }
  ],
  "metadata": {
    "project_id": "proj_9f3c2a1b4d5e",
    "project_name": "Contratos 2026",
    "model": "gemini-2.0-flash",
    "provider": "gemini",
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "retrieved_chunks": 3,
    "cited_chunks": 1,
    "sufficient_context": true,
    "citation_mode": "explicit",
    "latency_ms": 482.1,
    "usage": {
      "prompt_tokens": 310,
      "completion_tokens": 24,
      "total_tokens": 334
    }
  }
}
```

---

## Guias de Extensibilidade

A plataforma foi estruturada sobre o **Princípio Aberto/Fechado (OCP)** — estender formatos, estratégias ou provedores não exige alterar a lógica central:

### Como adicionar um novo Parser
1. Implemente `DocumentParser` (ou herde `BaseExtensionParser`) em `app/infrastructure/parsers/`:
   ```python
   from pathlib import Path
   from app.domain.entities.document import ParsedDocument, ParsedSection
   from app.infrastructure.parsers.base import BaseExtensionParser

   class XMLParser(BaseExtensionParser):
       supported_extensions = frozenset({".xml"})

       def parse(self, file_path: Path, original_filename: str) -> ParsedDocument:
           text = file_path.read_text(encoding="utf-8")
           return ParsedDocument(
               filename=original_filename,
               file_type=".xml",
               sections=[ParsedSection(content=text, location="xml:root")],
           )
   ```
2. Registre em `build_default_parser_registry()` (`app/infrastructure/parsers/registry.py`) ou dinamicamente via `registry.register(XMLParser())`.

### Como adicionar uma nova Estratégia de Chunking
1. Adicione o novo identificador em `ChunkingStrategyType` (`app/domain/entities/project.py`).
2. Implemente o protocolo `ChunkingStrategy` em `app/services/chunking/`.
3. Mapeie a estratégia em `ChunkerFactory.get_chunker(...)` (`app/services/chunking/factory.py`).

### Como adicionar um novo Provedor de Embeddings
1. Adicione o tipo em `EmbeddingProviderType` (`app/domain/entities/project.py`).
2. Implemente `EmbeddingProvider` (`embed_texts` e `embed_query`) em `app/infrastructure/embeddings/` chamando `validate_embeddings(...)`.
3. Registre em `build_default_embedding_factory()` (`app/infrastructure/embeddings/factory.py`) ou via `factory.register(...)`.

### Como adicionar um novo Provedor de LLM
1. Adicione o tipo em `LLMProviderType` (`app/domain/entities/llm.py`).
2. Implemente `LLMProvider` (`descriptor`, `generate`, `test_connection`, `list_models`) em `app/infrastructure/llm_providers/`.
3. Registre em `build_default_llm_factory()` (`app/infrastructure/llm_providers/factory.py`) ou via `factory.register(...)`. O `RAGEngine` e o frontend o reconhecerão automaticamente.

---

## Testes, Lint e Tipagem Estática

Toda a suíte de testes executa **100% offline** (sem API keys reais ou downloads de modelos):

```bash
# Testes unitários e de integração com cobertura
pytest --cov=app --cov-report=term-missing

# Lint e estilo de código
ruff check app tests

# Checagem de tipagem estática
mypy app tests
```
