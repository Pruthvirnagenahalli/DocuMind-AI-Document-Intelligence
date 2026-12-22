export interface HealthStatus {
  status: string;
}

export interface DbHealthResponse {
  status: string;
  database: string;
  detail?: string;
}

export interface VectorHealthResponse {
  status: string;
  vector_store: string;
  collection?: string;
  vector_count?: number;
  detail?: string;
}

export interface LlmHealthResponse {
  status: string;
  ollama: string;
  model: string;
  model_available: boolean;
  available_models: string[];
  detail: string;
}

export interface DocumentUploadResponse {
  id: string;
  filename: string;
  file_type: string;
  file_size_bytes: number;
  extracted_text: string;
  page_count: number;
  chunk_count: number;
  status: string;
  created_at: string;
  message: string;
}

export interface DocumentListItem {
  id: string;
  filename: string;
  file_type: string;
  file_size_bytes: number;
  content_sha256: string;
  page_count: number;
  chunk_count: number;
  status: string;
  created_at: string;
  updated_at: string;
}

export interface DocumentDetailResponse extends DocumentListItem {
  extracted_text: string;
}

export interface PaginatedDocumentsResponse {
  items: DocumentListItem[];
  total: number;
  skip: number;
  limit: number;
}

export interface DocumentChunkResponse {
  id: string;
  document_id: string;
  chunk_index: number;
  page_number: number;
  chunk_text: string;
  word_count: number;
  created_at: string;
}

export interface ReindexResponse {
  document_id: string;
  indexed_chunks: number;
  status: string;
  message: string;
}

export type SummaryType = "brief" | "detailed" | "bullet_points";

export interface SummarizeRequest {
  summary_type: SummaryType;
}

export interface SummaryResponse {
  id: string;
  document_id: string;
  summary_type: string;
  content: string;
  model_name: string | null;
  created_at: string;
  updated_at: string;
}

export interface SearchRequest {
  query: string;
  top_k?: number;
  document_id?: string | null;
  page_number?: number | null;
}

export interface SearchResultItem {
  chunk_id: string;
  document_id: string;
  filename: string;
  file_type: string;
  page_number: number;
  chunk_index: number;
  chunk_text: string;
  score: number;
}

export interface SearchResponse {
  query: string;
  results: SearchResultItem[];
  total_results: number;
}

export interface CitationItem {
  source_index: number;
  chunk_id: string;
  document_id: string;
  filename: string;
  file_type: string;
  page_number: number;
  chunk_index: number;
  score: number;
  excerpt: string;
}

export type ChatRole = "user" | "assistant" | "system";

export interface ChatSessionResponse {
  id: string;
  document_id: string | null;
  title: string | null;
  created_at: string;
  updated_at: string;
}

export interface ChatMessageResponse {
  id: string;
  session_id: string;
  role: ChatRole;
  content: string;
  citations: CitationItem[] | null;
  created_at: string;
}

export interface AskRequest {
  question: string;
  session_id?: string | null;
  document_id?: string | null;
  page_number?: number | null;
  top_k?: number | null;
}

export interface DocumentAskRequest {
  question: string;
  session_id?: string | null;
  page_number?: number | null;
  top_k?: number | null;
}

export interface AskResponse {
  session_id: string;
  user_message_id: string;
  assistant_message_id: string;
  question: string;
  answer: string;
  citations: CitationItem[];
  used_llm: boolean;
  insufficient_context: boolean;
  model_name: string | null;
}

export type RagStreamEvent =
  | {
      type: "meta";
      citations: CitationItem[];
      used_llm: boolean;
      insufficient_context: boolean;
      model_name: string | null;
    }
  | { type: "token"; content: string }
  | ({ type: "done" } & AskResponse)
  | { type: "error"; code: string; detail: string };

export type SummaryStreamEvent =
  | {
      type: "meta";
      document_id: string;
      summary_type: SummaryType;
      model_name: string;
    }
  | { type: "token"; content: string }
  | { type: "done"; summary: SummaryResponse }
  | { type: "error"; code: string; detail: string };
