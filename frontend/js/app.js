import { api } from "./api.js";

const state = {
  projects: [],
  selectedProjectId: null,
  documents: [],
  providers: { llm_providers: [], embedding_providers: [] },
  searchMode: "vector", // "vector" | "rag"
};

const EMBEDDING_DEFAULT_MODELS = {
  sentence_transformers: "sentence-transformers/all-MiniLM-L6-v2",
  ollama: "nomic-embed-text",
  openai: "text-embedding-3-small",
};

const LLM_DEFAULT_MODELS = {
  openai: "gpt-4o-mini",
  anthropic: "claude-3-5-sonnet-latest",
  gemini: "gemini-2.0-flash",
  ollama: "llama3.2",
  openai_compatible: "gpt-4o-mini",
};

const STRATEGY_LABELS = {
  fixed_size: "Fixed Size",
  recursive: "Recursive",
  sentence: "Sentence",
  semantic: "Semantic",
};

function escapeHtml(raw) {
  return String(raw ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function formatBytes(bytes) {
  if (!bytes || bytes < 1024) return `${bytes || 0} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function showToast(message, type = "info") {
  const container = document.getElementById("toast-container");
  const el = document.createElement("div");
  el.className = `toast ${type === "error" ? "toast-error" : type === "success" ? "toast-success" : ""}`;
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => el.remove(), 4500);
}

function getSelectedProject() {
  return state.projects.find((p) => p.id === state.selectedProjectId) || null;
}

/* ---------------- Health ---------------- */
async function refreshHealth() {
  const pill = document.getElementById("health-pill");
  const text = document.getElementById("health-text");
  try {
    const res = await api.getReadiness();
    if (res.status === "ready") {
      pill.className = "health-pill health-ok";
      text.textContent = "DB + ChromaDB prontos";
    } else {
      pill.className = "health-pill health-error";
      text.textContent = "Serviço degradado";
    }
  } catch {
    pill.className = "health-pill health-error";
    text.textContent = "API indisponível";
  }
}

/* ---------------- Providers ---------------- */
async function loadProviders() {
  try {
    const catalog = await api.listProviders();
    state.providers = catalog;
    const select = document.getElementById("llm-provider");
    select.innerHTML = catalog.llm_providers
      .map((p) => `<option value="${escapeHtml(p.id)}">${escapeHtml(p.name)}</option>`)
      .join("");
    syncLLMProviderDefaults();
  } catch (err) {
    showToast(`Falha ao carregar provedores: ${err.message}`, "error");
  }
}

function syncLLMProviderDefaults() {
  const providerId = document.getElementById("llm-provider").value;
  const descriptor = state.providers.llm_providers.find((p) => p.id === providerId);
  const modelInput = document.getElementById("llm-model");
  const baseUrlInput = document.getElementById("llm-base-url");
  const apiKeyInput = document.getElementById("llm-api-key");

  modelInput.value = LLM_DEFAULT_MODELS[providerId] || "";
  baseUrlInput.value = descriptor?.default_base_url || "";
  apiKeyInput.placeholder = descriptor?.requires_api_key
    ? "Obrigatória (mantida apenas em memória)"
    : "Opcional para este provedor";
  document.getElementById("llm-test-status").classList.add("hidden");
}

/* ---------------- Projects ---------------- */
async function loadProjects() {
  try {
    const res = await api.listProjects();
    state.projects = res.items || [];
    if (
      state.selectedProjectId &&
      !state.projects.some((p) => p.id === state.selectedProjectId)
    ) {
      state.selectedProjectId = null;
    }
    if (!state.selectedProjectId && state.projects.length > 0) {
      state.selectedProjectId = state.projects[0].id;
    }
    renderProjectsSidebar();
    renderSearchProjectSelect();
    await renderSelectedProject();
  } catch (err) {
    showToast(`Erro ao listar projetos: ${err.message}`, "error");
  }
}

function renderProjectsSidebar() {
  const list = document.getElementById("projects-list");
  const empty = document.getElementById("projects-empty");
  if (state.projects.length === 0) {
    list.innerHTML = "";
    empty.classList.remove("hidden");
    return;
  }
  empty.classList.add("hidden");
  list.innerHTML = state.projects
    .map((p) => {
      const activeClass = p.id === state.selectedProjectId ? "active" : "";
      const strategyLabel = STRATEGY_LABELS[p.chunking_strategy] || p.chunking_strategy;
      return `
        <li class="project-item ${activeClass}" data-project-id="${escapeHtml(p.id)}">
          <div class="project-item-title">${escapeHtml(p.name)}</div>
          <div class="project-item-meta">
            <span class="badge badge-accent">${escapeHtml(strategyLabel)}</span>
            <span>${p.document_count} doc(s)</span>
          </div>
        </li>
      `;
    })
    .join("");

  list.querySelectorAll(".project-item").forEach((el) => {
    el.addEventListener("click", async () => {
      state.selectedProjectId = el.dataset.projectId;
      renderProjectsSidebar();
      syncSearchProjectSelection();
      await renderSelectedProject();
    });
  });
}

function renderSearchProjectSelect() {
  const select = document.getElementById("search-project-select");
  if (state.projects.length === 0) {
    select.innerHTML = `<option value="">Crie um projeto primeiro</option>`;
    document.getElementById("search-project-meta").textContent = "";
    return;
  }
  const previous = select.value;
  select.innerHTML = state.projects
    .map((p) => {
      const strat = STRATEGY_LABELS[p.chunking_strategy] || p.chunking_strategy;
      return `<option value="${escapeHtml(p.id)}">${escapeHtml(p.name)} (${escapeHtml(strat)} · ${p.document_count} docs)</option>`;
    })
    .join("");
  if (state.projects.some((p) => p.id === previous)) {
    select.value = previous;
  } else if (state.selectedProjectId) {
    select.value = state.selectedProjectId;
  }
  updateSearchProjectMeta();
}

function syncSearchProjectSelection() {
  const select = document.getElementById("search-project-select");
  if (state.selectedProjectId && state.projects.some((p) => p.id === state.selectedProjectId)) {
    select.value = state.selectedProjectId;
    updateSearchProjectMeta();
  }
}

function updateSearchProjectMeta() {
  const targetId = document.getElementById("search-project-select").value;
  const proj = state.projects.find((p) => p.id === targetId);
  const el = document.getElementById("search-project-meta");
  if (!proj) {
    el.textContent = "";
    return;
  }
  const dim = proj.embedding_config.dimension ? `${proj.embedding_config.dimension}d` : "auto";
  el.textContent = `Chunking fixo: ${STRATEGY_LABELS[proj.chunking_strategy] || proj.chunking_strategy} | Embedding: ${proj.embedding_config.provider} / ${proj.embedding_config.model} (${dim})`;
}

async function renderSelectedProject() {
  const emptyView = document.getElementById("no-project-selected");
  const detailView = document.getElementById("project-detail-view");
  const project = getSelectedProject();

  if (!project) {
    emptyView.classList.remove("hidden");
    detailView.classList.add("hidden");
    return;
  }

  emptyView.classList.add("hidden");
  detailView.classList.remove("hidden");

  document.getElementById("active-project-name").textContent = project.name;
  document.getElementById("active-project-desc").textContent =
    project.description || "Sem descrição.";
  document.getElementById("active-project-strategy").textContent =
    `Chunking: ${STRATEGY_LABELS[project.chunking_strategy] || project.chunking_strategy}`;
  document.getElementById("active-project-embedding").textContent =
    `${project.embedding_config.provider} · ${project.embedding_config.model}`;

  const cfg = project.chunking_config;
  const chips = [
    `chunk_size=${cfg.chunk_size}`,
    `overlap=${cfg.chunk_overlap}`,
    `min=${cfg.min_chunk_size}`,
  ];
  if (project.chunking_strategy === "fixed_size") {
    chips.push(`unit=${cfg.length_unit}`);
  }
  if (project.chunking_strategy === "semantic") {
    chips.push(`semantic_threshold=${cfg.semantic_threshold}`);
  }
  if (project.embedding_config.dimension) {
    chips.push(`dim=${project.embedding_config.dimension}`);
  }
  document.getElementById("active-project-params").innerHTML = chips
    .map((c) => `<span class="chip">${escapeHtml(c)}</span>`)
    .join("");

  const embKeyRow = document.getElementById("embedding-key-row");
  embKeyRow.classList.toggle("hidden", project.embedding_config.provider !== "openai");

  await loadDocuments(project.id);
}

/* ---------------- Documents ---------------- */
async function loadDocuments(projectId) {
  try {
    const res = await api.listDocuments(projectId);
    state.documents = res.items || [];
    renderDocumentsTable();
  } catch (err) {
    showToast(`Erro ao carregar documentos: ${err.message}`, "error");
  }
}

function renderDocumentsTable() {
  const tbody = document.getElementById("documents-tbody");
  const empty = document.getElementById("docs-empty");
  document.getElementById("docs-count").textContent = String(state.documents.length);

  if (state.documents.length === 0) {
    tbody.innerHTML = "";
    empty.classList.remove("hidden");
    return;
  }
  empty.classList.add("hidden");

  tbody.innerHTML = state.documents
    .map((doc) => {
      const statusClass = `badge-${doc.status.toLowerCase()}`;
      const errorHtml = doc.error_message
        ? `<span class="error-hint">${escapeHtml(doc.error_message)}</span>`
        : "";
      return `
        <tr>
          <td>
            <strong>${escapeHtml(doc.filename)}</strong>
            ${errorHtml}
          </td>
          <td><code>${escapeHtml(doc.file_type)}</code></td>
          <td><span class="badge ${statusClass}">${escapeHtml(doc.status)}</span></td>
          <td>${doc.chunk_count}</td>
          <td>${formatBytes(doc.file_size_bytes)}</td>
          <td class="align-right">
            <div class="row-actions">
              <button class="btn btn-ghost btn-sm" data-action="chunks" data-doc-id="${escapeHtml(doc.id)}" data-doc-name="${escapeHtml(doc.filename)}">
                Chunks
              </button>
              <button class="btn btn-ghost btn-sm" data-action="reprocess" data-doc-id="${escapeHtml(doc.id)}">
                Reprocessar
              </button>
              <button class="btn btn-danger btn-sm" data-action="delete" data-doc-id="${escapeHtml(doc.id)}">
                Excluir
              </button>
            </div>
          </td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("button[data-action]").forEach((btn) => {
    btn.addEventListener("click", () => handleDocumentAction(btn.dataset));
  });
}

async function handleDocumentAction({ action, docId, docName }) {
  const embeddingKey = document.getElementById("upload-embedding-key").value;
  if (action === "chunks") {
    await openChunksModal(docId, docName);
    return;
  }
  if (action === "reprocess") {
    try {
      const updated = await api.reprocessDocument(docId, embeddingKey);
      showToast(
        updated.status === "COMPLETED"
          ? `Documento reprocessado (${updated.chunk_count} chunks).`
          : `Reprocessamento falhou: ${updated.error_message}`,
        updated.status === "COMPLETED" ? "success" : "error"
      );
      await loadProjects();
    } catch (err) {
      showToast(`Erro ao reprocessar: ${err.message}`, "error");
    }
    return;
  }
  if (action === "delete") {
    if (!confirm("Excluir este documento e todos os seus vetores do ChromaDB?")) return;
    try {
      await api.deleteDocument(docId);
      showToast("Documento e vetores removidos.", "success");
      await loadProjects();
    } catch (err) {
      showToast(`Erro ao excluir: ${err.message}`, "error");
    }
  }
}

async function openChunksModal(documentId, filename) {
  const modal = document.getElementById("modal-chunks");
  const title = document.getElementById("modal-chunks-title");
  const body = document.getElementById("modal-chunks-body");
  title.textContent = `Chunks — ${filename}`;
  body.innerHTML = `<p class="muted">Carregando chunks...</p>`;
  modal.classList.remove("hidden");

  try {
    const res = await api.getDocumentChunks(documentId);
    if (!res.items.length) {
      body.innerHTML = `<p class="muted">Nenhum chunk indexado para este documento.</p>`;
      return;
    }
    body.innerHTML = res.items
      .map(
        (c) => `
        <div class="chunk-card">
          <div class="chunk-header">
            <span>
              <strong>#${c.chunk_index}</strong> ·
              <code>${escapeHtml(c.chunk_id)}</code>
            </span>
            <span class="muted">
              ${c.page ? `Pág. ${c.page}` : escapeHtml(c.location || "origem")} ·
              ${escapeHtml(c.chunking_strategy)}
            </span>
          </div>
          <p class="chunk-content">${escapeHtml(c.content)}</p>
        </div>
      `
      )
      .join("");
  } catch (err) {
    body.innerHTML = `<p class="error-hint">Erro ao carregar chunks: ${escapeHtml(err.message)}</p>`;
  }
}

async function handleFilesUpload(fileList) {
  const project = getSelectedProject();
  if (!project || !fileList || fileList.length === 0) return;

  const progress = document.getElementById("upload-progress");
  const embeddingKey = document.getElementById("upload-embedding-key").value;
  progress.classList.remove("hidden");

  for (let i = 0; i < fileList.length; i++) {
    const file = fileList[i];
    progress.textContent = `Processando (${i + 1}/${fileList.length}): ${file.name}...`;
    try {
      const doc = await api.uploadDocument(project.id, file, embeddingKey);
      if (doc.status === "COMPLETED") {
        showToast(`"${doc.filename}" indexado (${doc.chunk_count} chunks).`, "success");
      } else {
        showToast(`"${doc.filename}" falhou: ${doc.error_message || "erro"}`, "error");
      }
    } catch (err) {
      showToast(`Erro no upload de "${file.name}": ${err.message}`, "error");
    }
  }

  progress.classList.add("hidden");
  document.getElementById("file-input").value = "";
  await loadProjects();
}

/* ---------------- Search & RAG ---------------- */
function setSearchMode(mode) {
  state.searchMode = mode;
  document.getElementById("mode-btn-vector").classList.toggle("active", mode === "vector");
  document.getElementById("mode-btn-rag").classList.toggle("active", mode === "rag");
  document.getElementById("rag-llm-panel").classList.toggle("hidden", mode !== "rag");
  document.getElementById("search-query-label").textContent =
    mode === "rag" ? "Pergunta para resposta fundamentada (RAG)" : "Consulta semântica (Sem IA)";
  document.getElementById("btn-run-search").textContent =
    mode === "rag" ? "Consultar com IA (RAG)" : "Executar Busca Semântica";
}

async function runSearchOrRag(event) {
  event.preventDefault();
  const projectId = document.getElementById("search-project-select").value;
  if (!projectId) {
    showToast("Selecione um projeto antes de pesquisar.", "error");
    return;
  }

  const query = document.getElementById("search-query-input").value.trim();
  const topK = Number(document.getElementById("search-top-k").value) || 5;
  const thresholdRaw = document.getElementById("search-threshold").value;
  const scoreThreshold = thresholdRaw !== "" ? Number(thresholdRaw) : null;
  const fileType = document.getElementById("search-filter-filetype").value;
  const embeddingApiKey = document.getElementById("search-embedding-key").value;
  const filters = fileType ? { file_type: fileType } : null;

  const btn = document.getElementById("btn-run-search");
  const container = document.getElementById("search-results-container");
  btn.disabled = true;
  container.classList.remove("hidden");
  container.innerHTML = `<div class="card"><p class="muted">Executando consulta...</p></div>`;

  try {
    if (state.searchMode === "vector") {
      const res = await api.semanticSearch(
        {
          project_id: projectId,
          query,
          top_k: topK,
          score_threshold: scoreThreshold,
          filters,
          include_scores: true,
        },
        embeddingApiKey
      );
      renderVectorResults(res);
    } else {
      const provider = document.getElementById("llm-provider").value;
      const model = document.getElementById("llm-model").value.trim();
      const apiKey = document.getElementById("llm-api-key").value.trim();
      const baseUrl = document.getElementById("llm-base-url").value.trim();
      const temperature = Number(document.getElementById("llm-temperature").value);
      const maxTokensRaw = document.getElementById("llm-max-tokens").value.trim();
      const maxTokens = maxTokensRaw !== "" ? Number(maxTokensRaw) : null;

      if (!model) {
        throw new Error("Informe o nome do modelo LLM.");
      }

      const res = await api.ragQuery(
        {
          project_id: projectId,
          question: query,
          top_k: topK,
          score_threshold: scoreThreshold,
          filters,
          llm: {
            provider,
            model,
            api_key: apiKey || null,
            base_url: baseUrl || null,
            temperature: Number.isNaN(temperature) ? 0.1 : temperature,
            max_tokens: maxTokens,
          },
        },
        { providerApiKey: apiKey, embeddingApiKey }
      );
      renderRagResults(res);
    }
  } catch (err) {
    container.innerHTML = `<div class="card"><p class="error-hint">${escapeHtml(err.message)}</p></div>`;
    showToast(err.message, "error");
  } finally {
    btn.disabled = false;
  }
}

function renderScoreBar(score) {
  if (score === null || score === undefined) return "";
  const pct = Math.round(score * 100);
  return `
    <span class="score-bar-wrap" title="Score de similaridade">
      <span class="score-bar"><span class="score-bar-fill" style="width:${pct}%"></span></span>
      <strong>${pct}%</strong>
    </span>
  `;
}

function renderVectorResults(res) {
  const container = document.getElementById("search-results-container");
  const header = `
    <div class="card">
      <div class="card-header-row">
        <h3>Resultados Semânticos — ${escapeHtml(res.project_name)} (${res.total})</h3>
        <span class="muted small">${escapeHtml(res.embedding_model)} · ${res.search_time_ms} ms</span>
      </div>
      ${
        res.results.length === 0
          ? `<p class="muted">Nenhum chunk relevante encontrado para os filtros/threshold informados.</p>`
          : res.results
              .map(
                (item, idx) => `
              <div class="chunk-card">
                <div class="chunk-header">
                  <span>
                    <span class="badge badge-accent">#${idx + 1}</span>
                    <strong>${escapeHtml(item.filename)}</strong>
                    <span class="muted">
                      · ${item.page ? `Pág. ${item.page}` : escapeHtml(item.location || "trecho")}
                      · <code>${escapeHtml(item.chunk_id)}</code>
                    </span>
                  </span>
                  ${renderScoreBar(item.relevance_score)}
                </div>
                <p class="chunk-content">${escapeHtml(item.content)}</p>
              </div>
            `
              )
              .join("")
      }
    </div>
  `;
  container.innerHTML = header;
  container.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function renderRagResults(res) {
  const container = document.getElementById("search-results-container");
  const meta = res.metadata;
  const tokens = meta.usage?.total_tokens != null ? `${meta.usage.total_tokens} tokens` : "n/a";
  const answerContent = res.answer && res.answer.trim()
    ? `<div class="answer-text">${escapeHtml(res.answer)}</div>`
    : `<p class="error-hint">O modelo retornou uma resposta vazia. Aumente Max Tokens (ex.: 4096+) ou tente outro modelo.</p>`;

  const citationsHtml =
    res.citations.length === 0
      ? `<p class="muted small">Nenhuma citação associada (contexto insuficiente).</p>`
      : res.citations
          .map(
            (c) => `
          <div class="chunk-card">
            <div class="chunk-header">
              <span>
                <span class="badge badge-accent">[${escapeHtml(c.source_id)}]</span>
                <strong>${escapeHtml(c.filename)}</strong>
                <span class="muted">
                  · ${c.page ? `Pág. ${c.page}` : escapeHtml(c.location || "origem")}
                  · <code>${escapeHtml(c.chunk_id)}</code>
                </span>
              </span>
              ${renderScoreBar(c.relevance_score)}
            </div>
            <p class="chunk-content">${escapeHtml(c.content)}</p>
          </div>
        `
          )
          .join("");

  container.innerHTML = `
    <div class="card answer-card">
      <div class="card-header-row">
        <h3>Resposta Fundamentada — ${escapeHtml(meta.project_name)}</h3>
        <span class="badge ${meta.sufficient_context ? "badge-completed" : "badge-pending"}">
          ${meta.sufficient_context ? "Grounded" : "Contexto insuficiente"}
        </span>
      </div>
      ${answerContent}
      <div class="param-chips">
        <span class="chip">provider=${escapeHtml(meta.provider)}</span>
        <span class="chip">model=${escapeHtml(meta.model)}</span>
        <span class="chip">retrieved=${meta.retrieved_chunks}</span>
        <span class="chip">cited=${meta.cited_chunks}</span>
        <span class="chip">mode=${escapeHtml(meta.citation_mode)}</span>
        <span class="chip">latency=${meta.latency_ms}ms</span>
        <span class="chip">tokens=${escapeHtml(tokens)}</span>
      </div>
    </div>
    <div class="card">
      <div class="card-header-row">
        <h3>Citações Verificadas (${res.citations.length})</h3>
        <span class="muted small">Rastreadas e validadas diretamente contra o ChromaDB</span>
      </div>
      ${citationsHtml}
    </div>
  `;
  container.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

/* ---------------- Event Listeners & Init ---------------- */
function setupModalsAndForms() {
  // Tabs
  document.querySelectorAll(".tab").forEach((tabBtn) => {
    tabBtn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      tabBtn.classList.add("active");
      document.getElementById(`tab-${tabBtn.dataset.tab}`).classList.add("active");
    });
  });

  // Open/Close modals
  document.getElementById("btn-open-project-modal").addEventListener("click", () => {
    document.getElementById("modal-project").classList.remove("hidden");
  });
  document.querySelectorAll("[data-close-modal]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById(btn.dataset.closeModal).classList.add("hidden");
    });
  });

  // Dynamic project strategy fields
  const strategySel = document.getElementById("proj-strategy");
  const updateStrategyFields = () => {
    const val = strategySel.value;
    document.getElementById("group-length-unit").classList.toggle("hidden", val !== "fixed_size");
    document
      .getElementById("group-semantic-threshold")
      .classList.toggle("hidden", val !== "semantic");
  };
  strategySel.addEventListener("change", updateStrategyFields);
  updateStrategyFields();

  // Dynamic embedding model default
  document.getElementById("proj-emb-provider").addEventListener("change", (e) => {
    const prov = e.target.value;
    document.getElementById("proj-emb-model").value = EMBEDDING_DEFAULT_MODELS[prov] || "";
  });

  // Create project submit
  document.getElementById("create-project-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const payload = {
      name: document.getElementById("proj-name").value.trim(),
      description: document.getElementById("proj-desc").value.trim() || null,
      chunking_strategy: document.getElementById("proj-strategy").value,
      chunking_config: {
        chunk_size: Number(document.getElementById("proj-chunk-size").value),
        chunk_overlap: Number(document.getElementById("proj-chunk-overlap").value),
        min_chunk_size: Number(document.getElementById("proj-min-chunk").value),
        length_unit: document.getElementById("proj-length-unit").value,
        semantic_threshold: Number(document.getElementById("proj-semantic-threshold").value),
      },
      embedding_config: {
        provider: document.getElementById("proj-emb-provider").value,
        model: document.getElementById("proj-emb-model").value.trim(),
        base_url: document.getElementById("proj-emb-base-url").value.trim() || null,
      },
    };

    try {
      const created = await api.createProject(payload);
      state.selectedProjectId = created.id;
      document.getElementById("create-project-form").reset();
      updateStrategyFields();
      document.getElementById("modal-project").classList.add("hidden");
      showToast(`Projeto "${created.name}" criado com sucesso.`, "success");
      await loadProjects();
    } catch (err) {
      showToast(`Erro ao criar projeto: ${err.message}`, "error");
    }
  });

  // Delete project
  document.getElementById("btn-delete-project").addEventListener("click", async () => {
    const proj = getSelectedProject();
    if (!proj) return;
    if (!confirm(`Excluir o projeto "${proj.name}", seus documentos e sua coleção vetorial?`)) {
      return;
    }
    try {
      await api.deleteProject(proj.id);
      showToast(`Projeto "${proj.name}" excluído.`, "success");
      state.selectedProjectId = null;
      await loadProjects();
    } catch (err) {
      showToast(`Erro ao excluir projeto: ${err.message}`, "error");
    }
  });

  // Upload dropzone
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  dropzone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => handleFilesUpload(fileInput.files));
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    handleFilesUpload(e.dataTransfer.files);
  });

  document.getElementById("btn-refresh-docs").addEventListener("click", async () => {
    const proj = getSelectedProject();
    if (proj) await loadDocuments(proj.id);
  });

  // Search controls
  document.getElementById("search-project-select").addEventListener("change", updateSearchProjectMeta);
  document.getElementById("mode-btn-vector").addEventListener("click", () => setSearchMode("vector"));
  document.getElementById("mode-btn-rag").addEventListener("click", () => setSearchMode("rag"));
  document.getElementById("llm-provider").addEventListener("change", syncLLMProviderDefaults);
  document.getElementById("search-form").addEventListener("submit", runSearchOrRag);

  // Fetch models
  document.getElementById("btn-fetch-models").addEventListener("click", async () => {
    const provider = document.getElementById("llm-provider").value;
    const baseUrl = document.getElementById("llm-base-url").value;
    const apiKey = document.getElementById("llm-api-key").value;
    const statusEl = document.getElementById("llm-test-status");
    try {
      const res = await api.listAvailableModels(provider, baseUrl, apiKey);
      const datalist = document.getElementById("llm-models-datalist");
      datalist.innerHTML = res.models
        .map((m) => `<option value="${escapeHtml(m)}"></option>`)
        .join("");
      if (res.models.length > 0 && !document.getElementById("llm-model").value) {
        document.getElementById("llm-model").value = res.models[0];
      }
      statusEl.className = "inline-status ok";
      statusEl.textContent = `${res.total} modelo(s) carregado(s) para ${provider}.`;
      statusEl.classList.remove("hidden");
    } catch (err) {
      statusEl.className = "inline-status err";
      statusEl.textContent = `Falha ao listar modelos: ${err.message}`;
      statusEl.classList.remove("hidden");
    }
  });

  // Test LLM connection
  document.getElementById("btn-test-llm").addEventListener("click", async () => {
    const provider = document.getElementById("llm-provider").value;
    const model = document.getElementById("llm-model").value.trim() || "default";
    const apiKey = document.getElementById("llm-api-key").value.trim() || null;
    const baseUrl = document.getElementById("llm-base-url").value.trim() || null;
    const statusEl = document.getElementById("llm-test-status");
    try {
      const res = await api.testProviderConnection({
        provider,
        model,
        api_key: apiKey,
        base_url: baseUrl,
      });
      statusEl.className = "inline-status ok";
      statusEl.textContent = `✓ ${res.message} (${res.latency_ms} ms)`;
      statusEl.classList.remove("hidden");
    } catch (err) {
      statusEl.className = "inline-status err";
      statusEl.textContent = `✕ ${err.message}`;
      statusEl.classList.remove("hidden");
    }
  });
}

async function init() {
  setupModalsAndForms();
  await Promise.all([refreshHealth(), loadProviders(), loadProjects()]);
}

init();
