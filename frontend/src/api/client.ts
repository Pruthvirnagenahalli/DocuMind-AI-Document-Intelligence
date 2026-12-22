import type {
  AskRequest,
  AskResponse,
  ChatMessageResponse,
  ChatSessionResponse,
  DbHealthResponse,
  DocumentAskRequest,
  DocumentChunkResponse,
  DocumentDetailResponse,
  DocumentUploadResponse,
  HealthStatus,
  LlmHealthResponse,
  PaginatedDocumentsResponse,
  ReindexResponse,
  SearchRequest,
  SearchResponse,
  SummaryResponse,
  SummaryType,
  VectorHealthResponse,
} from "../types/api";

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);

  if (response.status === 204) {
    return undefined as T;
  }

  let data: unknown = null;
  const contentType = response.headers.get("content-type") ?? "";
  if (contentType.includes("application/json")) {
    data = await response.json();
  } else {
    const text = await response.text();
    data = text ? { detail: text } : null;
  }

  if (!response.ok) {
    const record = (data ?? {}) as { detail?: string; message?: string };
    const message =
      record.detail || record.message || `Request failed (${response.status})`;
    throw new ApiError(response.status, message);
  }

  return data as T;
}

export interface HealthSnapshot {
  api: { ok: boolean; label: string };
  db: { ok: boolean; label: string };
  vector: { ok: boolean; label: string; count?: number };
  llm: { ok: boolean; label: string; model?: string };
}

export async function fetchAllHealth(): Promise<HealthSnapshot> {
  const probe = async <T>(path: string): Promise<{ ok: boolean; data: T | null }> => {
    try {
      const res = await fetch(path);
      const data = (await res.json()) as T;
      return { ok: res.ok, data };
    } catch {
      return { ok: false, data: null };
    }
  };

  const [api, db, vector, llm] = await Promise.all([
    probe<HealthStatus>("/health"),
    probe<DbHealthResponse>("/health/db"),
    probe<VectorHealthResponse>("/health/vector"),
    probe<LlmHealthResponse>("/health/llm"),
  ]);

  return {
    api: {
      ok: api.ok && api.data?.status === "healthy",
      label: api.ok ? "API Online" : "API Offline",
    },
    db: {
      ok: db.ok && db.data?.database === "connected",
      label: db.ok ? "PostgreSQL Connected" : "PostgreSQL Unavailable",
    },
    vector: {
      ok: vector.ok && vector.data?.vector_store === "connected",
      label: vector.ok
        ? `ChromaDB (${vector.data?.vector_count ?? 0})`
        : "ChromaDB Unavailable",
      count: vector.data?.vector_count,
    },
    llm: {
      ok: llm.ok && llm.data?.model_available === true,
      label: llm.ok
        ? `Ollama (${llm.data?.model ?? "ready"})`
        : llm.data?.ollama === "model_missing"
          ? "Model Missing"
          : "Ollama Offline",
      model: llm.data?.model,
    },
  };
}

export async function uploadDocument(file: File): Promise<DocumentUploadResponse> {
  const formData = new FormData();
  formData.append("file", file);
  return request<DocumentUploadResponse>("/api/documents/upload", {
    method: "POST",
    body: formData,
  });
}

export async function listDocuments(
  skip = 0,
  limit = 20,
): Promise<PaginatedDocumentsResponse> {
  return request<PaginatedDocumentsResponse>(
    `/api/documents?skip=${encodeURIComponent(skip)}&limit=${encodeURIComponent(limit)}`,
  );
}

export async function getDocument(documentId: string): Promise<DocumentDetailResponse> {
  return request<DocumentDetailResponse>(
    `/api/documents/${encodeURIComponent(documentId)}`,
  );
}

export async function getDocumentChunks(
  documentId: string,
  pageNumber?: number | null,
): Promise<DocumentChunkResponse[]> {
  const query = pageNumber ? `?page_number=${encodeURIComponent(pageNumber)}` : "";
  return request<DocumentChunkResponse[]>(
    `/api/documents/${encodeURIComponent(documentId)}/chunks${query}`,
  );
}

export async function reindexDocument(documentId: string): Promise<ReindexResponse> {
  return request<ReindexResponse>(
    `/api/documents/${encodeURIComponent(documentId)}/reindex`,
    { method: "POST" },
  );
}

export async function deleteDocument(documentId: string): Promise<void> {
  return request<void>(`/api/documents/${encodeURIComponent(documentId)}`, {
    method: "DELETE",
  });
}

export async function listSummaries(documentId: string): Promise<SummaryResponse[]> {
  return request<SummaryResponse[]>(
    `/api/documents/${encodeURIComponent(documentId)}/summaries`,
  );
}

export async function generateSummary(
  documentId: string,
  summaryType: SummaryType,
): Promise<SummaryResponse> {
  return request<SummaryResponse>(
    `/api/documents/${encodeURIComponent(documentId)}/summarize`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ summary_type: summaryType }),
    },
  );
}

export async function deleteSummary(
  documentId: string,
  summaryId: string,
): Promise<void> {
  return request<void>(
    `/api/documents/${encodeURIComponent(documentId)}/summaries/${encodeURIComponent(summaryId)}`,
    { method: "DELETE" },
  );
}

export async function semanticSearch(payload: SearchRequest): Promise<SearchResponse> {
  return request<SearchResponse>("/api/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function listChatSessions(
  documentId?: string | null,
): Promise<ChatSessionResponse[]> {
  const query = documentId
    ? `?document_id=${encodeURIComponent(documentId)}&limit=50`
    : "?limit=50";
  return request<ChatSessionResponse[]>(`/api/chat/sessions${query}`);
}

export async function listChatMessages(
  sessionId: string,
): Promise<ChatMessageResponse[]> {
  return request<ChatMessageResponse[]>(
    `/api/chat/sessions/${encodeURIComponent(sessionId)}/messages`,
  );
}

export async function deleteChatSession(sessionId: string): Promise<void> {
  return request<void>(`/api/chat/sessions/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
  });
}

export async function askQuestion(payload: AskRequest): Promise<AskResponse> {
  return request<AskResponse>("/api/chat/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function askDocumentQuestion(
  documentId: string,
  payload: DocumentAskRequest,
): Promise<AskResponse> {
  return request<AskResponse>(
    `/api/documents/${encodeURIComponent(documentId)}/ask`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
  );
}

interface StreamOptions<T> {
  signal?: AbortSignal;
  onEvent: (event: T) => void;
}

async function streamNdjson<T>(
  path: string,
  body: unknown,
  { signal, onEvent }: StreamOptions<T>,
): Promise<void> {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const data = (await response.json()) as { detail?: string; message?: string };
      detail = data.detail || data.message || detail;
    } catch {
      // ignore non-JSON error body
    }
    throw new ApiError(response.status, detail);
  }

  if (!response.body) {
    throw new ApiError(500, "Streaming response body is unavailable.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";

      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line) continue;
        onEvent(JSON.parse(line) as T);
      }
    }

    buffer += decoder.decode();
    const trailing = buffer.trim();
    if (trailing) {
      onEvent(JSON.parse(trailing) as T);
    }
  } finally {
    reader.releaseLock();
  }
}

export async function askQuestionStream(
  payload: AskRequest,
  options: StreamOptions<import("../types/api").RagStreamEvent>,
): Promise<void> {
  return streamNdjson("/api/chat/ask/stream", payload, options);
}

export async function askDocumentQuestionStream(
  documentId: string,
  payload: DocumentAskRequest,
  options: StreamOptions<import("../types/api").RagStreamEvent>,
): Promise<void> {
  return streamNdjson(
    `/api/documents/${encodeURIComponent(documentId)}/ask/stream`,
    payload,
    options,
  );
}

export async function generateSummaryStream(
  documentId: string,
  summaryType: SummaryType,
  options: StreamOptions<import("../types/api").SummaryStreamEvent>,
): Promise<void> {
  return streamNdjson(
    `/api/documents/${encodeURIComponent(documentId)}/summarize/stream`,
    { summary_type: summaryType },
    options,
  );
}
