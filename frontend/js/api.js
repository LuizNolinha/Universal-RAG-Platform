/**
 * Typed-style HTTP client wrapper for Universal RAG Platform REST API.
 * Credentials are passed only in memory per request and never persisted.
 */

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  if (response.status === 204) {
    return null;
  }
  const text = await response.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { error: { message: text || `HTTP ${response.status}` } };
  }

  if (!response.ok) {
    const message =
      data?.error?.message ||
      data?.detail ||
      `Erro HTTP ${response.status}`;
    throw new Error(message);
  }
  return data;
}

export const api = {
  getReadiness() {
    return requestJson("/health/ready");
  },

  // Projects
  listProjects() {
    return requestJson("/api/v1/projects");
  },
  createProject(payload) {
    return requestJson("/api/v1/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },
  deleteProject(projectId) {
    return requestJson(`/api/v1/projects/${encodeURIComponent(projectId)}`, {
      method: "DELETE",
    });
  },

  // Documents
  listDocuments(projectId) {
    const params = new URLSearchParams({ project_id: projectId });
    return requestJson(`/api/v1/documents?${params.toString()}`);
  },
  uploadDocument(projectId, file, embeddingApiKey = "") {
    const formData = new FormData();
    formData.append("project_id", projectId);
    formData.append("file", file);
    const headers = {};
    if (embeddingApiKey.trim()) {
      headers["X-Embedding-API-Key"] = embeddingApiKey.trim();
    }
    return requestJson("/api/v1/documents/upload", {
      method: "POST",
      headers,
      body: formData,
    });
  },
  reprocessDocument(documentId, embeddingApiKey = "") {
    const headers = {};
    if (embeddingApiKey.trim()) {
      headers["X-Embedding-API-Key"] = embeddingApiKey.trim();
    }
    return requestJson(`/api/v1/documents/${encodeURIComponent(documentId)}/reprocess`, {
      method: "POST",
      headers,
    });
  },
  deleteDocument(documentId) {
    return requestJson(`/api/v1/documents/${encodeURIComponent(documentId)}`, {
      method: "DELETE",
    });
  },
  getDocumentChunks(documentId) {
    return requestJson(`/api/v1/documents/${encodeURIComponent(documentId)}/chunks`);
  },

  // Search (LLM-free)
  semanticSearch(payload, embeddingApiKey = "") {
    const headers = { "Content-Type": "application/json" };
    if (embeddingApiKey.trim()) {
      headers["X-Embedding-API-Key"] = embeddingApiKey.trim();
    }
    return requestJson("/api/v1/search", {
      method: "POST",
      headers,
      body: JSON.stringify(payload),
    });
  },

  // RAG (with LLM)
  ragQuery(payload, { providerApiKey = "", embeddingApiKey = "" } = {}) {
    const headers = { "Content-Type": "application/json" };
    if (providerApiKey.trim()) {
      headers["X-Provider-API-Key"] = providerApiKey.trim();
    }
    if (embeddingApiKey.trim()) {
      headers["X-Embedding-API-Key"] = embeddingApiKey.trim();
    }
    return requestJson("/api/v1/rag/query", {
      method: "POST",
      headers,
      body: JSON.stringify(payload),
    });
  },

  // Providers
  listProviders() {
    return requestJson("/api/v1/providers");
  },
  listAvailableModels(provider, baseUrl = "", apiKey = "") {
    const params = new URLSearchParams({ provider });
    if (baseUrl.trim()) {
      params.set("base_url", baseUrl.trim());
    }
    const headers = {};
    if (apiKey.trim()) {
      headers["X-Provider-API-Key"] = apiKey.trim();
    }
    return requestJson(`/api/v1/providers/available-models?${params.toString()}`, { headers });
  },
  testProviderConnection(payload) {
    return requestJson("/api/v1/providers/test-connection", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },
};
