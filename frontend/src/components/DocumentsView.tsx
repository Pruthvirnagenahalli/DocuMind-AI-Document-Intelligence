import { useRef, useState } from "react";
import {
  ApiError,
  deleteDocument,
  reindexDocument,
  uploadDocument,
} from "../api/client";
import type { DocumentListItem } from "../types/api";

interface DocumentsViewProps {
  documents: DocumentListItem[];
  total: number;
  skip: number;
  limit: number;
  loading: boolean;
  onPageChange: (nextSkip: number) => void;
  onRefresh: () => Promise<void>;
  onDocumentUploaded: () => Promise<void>;
  onDocumentDeleted: (documentId: string) => Promise<void>;
  onInspect: (documentId: string) => void;
  onAskDocument: (documentId: string) => void;
}

const ALLOWED_EXTENSIONS = [".pdf", ".docx", ".txt"];
const MAX_SIZE_BYTES = 10 * 1024 * 1024;

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatDate(iso: string): string {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : date.toLocaleString();
}

export function DocumentsView({
  documents,
  total,
  skip,
  limit,
  loading,
  onPageChange,
  onRefresh,
  onDocumentUploaded,
  onDocumentDeleted,
  onInspect,
  onAskDocument,
}: DocumentsViewProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<{
    kind: "success" | "warn" | "error";
    text: string;
  } | null>(null);

  const handleFile = async (file: File | undefined) => {
    if (!file) return;
    setFeedback(null);

    const lowerName = file.name.toLowerCase();
    if (!ALLOWED_EXTENSIONS.some((ext) => lowerName.endsWith(ext))) {
      setFeedback({
        kind: "error",
        text: "Only PDF, DOCX, and TXT files are supported.",
      });
      return;
    }

    if (file.size === 0) {
      setFeedback({ kind: "error", text: "The selected file is empty." });
      return;
    }

    if (file.size > MAX_SIZE_BYTES) {
      setFeedback({
        kind: "error",
        text: "File size must not exceed 10 MB.",
      });
      return;
    }

    setUploading(true);
    try {
      const result = await uploadDocument(file);
      if (result.status === "indexed") {
        setFeedback({
          kind: "success",
          text: `Uploaded and indexed "${result.filename}" (${result.page_count} page(s), ${result.chunk_count} chunk(s)).`,
        });
      } else {
        setFeedback({
          kind: "warn",
          text: `"${result.filename}" was saved, but vector indexing failed. Click Reindex to retry.`,
        });
      }
      await onDocumentUploaded();
    } catch (error) {
      setFeedback({
        kind: "error",
        text: error instanceof ApiError ? error.detail : "Upload failed.",
      });
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleReindex = async (doc: DocumentListItem) => {
    setFeedback(null);
    setBusyId(doc.id);
    try {
      const res = await reindexDocument(doc.id);
      setFeedback({
        kind: "success",
        text: `Reindexed "${doc.filename}" (${res.indexed_chunks} chunk(s)).`,
      });
      await onRefresh();
    } catch (error) {
      setFeedback({
        kind: "error",
        text: error instanceof ApiError ? error.detail : "Reindex failed.",
      });
    } finally {
      setBusyId(null);
    }
  };

  const handleDelete = async (doc: DocumentListItem) => {
    const confirmed = window.confirm(
      `Delete "${doc.filename}" and its chunks, summaries, and linked chat sessions?`,
    );
    if (!confirmed) return;

    setFeedback(null);
    setBusyId(doc.id);
    try {
      await deleteDocument(doc.id);
      setFeedback({ kind: "success", text: `Deleted "${doc.filename}".` });
      await onDocumentDeleted(doc.id);
    } catch (error) {
      setFeedback({
        kind: "error",
        text:
          error instanceof ApiError
            ? error.detail
            : "Delete failed. Document was preserved.",
      });
    } finally {
      setBusyId(null);
    }
  };

  const statusBadge = (status: string) => {
    if (status === "indexed") return <span className="badge badge-ok">Indexed</span>;
    if (status === "indexing_failed")
      return <span className="badge badge-warn">Indexing Failed</span>;
    return <span className="badge badge-neutral">{status}</span>;
  };

  const startItem = total === 0 ? 0 : skip + 1;
  const endItem = Math.min(skip + documents.length, total);

  return (
    <div className="stack">
      <section className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Upload Document</h2>
            <p className="card-subtitle">
              Supported formats: PDF, DOCX, TXT (max 10 MB). Uploaded files are chunked,
              stored in PostgreSQL, and indexed in ChromaDB.
            </p>
          </div>
        </div>

        <div
          className={`dropzone${dragActive ? " drag-active" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragActive(false);
            void handleFile(e.dataTransfer.files[0]);
          }}
        >
          <p className="dropzone-title">
            {uploading ? "Uploading and indexing..." : "Drop a file here or choose from disk"}
          </p>
          <p className="dropzone-meta">PDF, DOCX, or TXT up to 10 MB</p>
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.docx,.txt"
            style={{ display: "none" }}
            onChange={(e) => void handleFile(e.target.files?.[0])}
          />
          <button
            type="button"
            className="btn btn-primary"
            disabled={uploading}
            onClick={() => fileInputRef.current?.click()}
          >
            {uploading ? "Processing..." : "Select File"}
          </button>
        </div>

        {feedback && (
          <div
            className={`alert alert-${feedback.kind}`}
            style={{ marginTop: 12 }}
            role="status"
          >
            <span>{feedback.text}</span>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setFeedback(null)}
            >
              Dismiss
            </button>
          </div>
        )}
      </section>

      <section className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Document Library</h2>
            <p className="card-subtitle">
              {total} persisted document{total === 1 ? "" : "s"}
            </p>
          </div>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => void onRefresh()}
            disabled={loading}
          >
            {loading ? "Loading..." : "Refresh List"}
          </button>
        </div>

        {loading && documents.length === 0 ? (
          <div className="empty-state">Loading documents...</div>
        ) : documents.length === 0 ? (
          <div className="empty-state">
            <strong>No documents uploaded yet</strong>
            Upload a PDF, DOCX, or TXT file above to get started.
          </div>
        ) : (
          <>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Filename</th>
                    <th>Type</th>
                    <th>Size</th>
                    <th>Pages</th>
                    <th>Chunks</th>
                    <th>Status</th>
                    <th>Uploaded</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {documents.map((doc) => (
                    <tr key={doc.id}>
                      <td>
                        <strong>{doc.filename}</strong>
                      </td>
                      <td>{doc.file_type.replace(".", "").toUpperCase()}</td>
                      <td>{formatBytes(doc.file_size_bytes)}</td>
                      <td>{doc.page_count}</td>
                      <td>{doc.chunk_count}</td>
                      <td>{statusBadge(doc.status)}</td>
                      <td>{formatDate(doc.created_at)}</td>
                      <td>
                        <div className="row-actions">
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => onInspect(doc.id)}
                          >
                            Inspect
                          </button>
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => onAskDocument(doc.id)}
                          >
                            Ask
                          </button>
                          <button
                            type="button"
                            className="btn btn-sm"
                            disabled={busyId === doc.id}
                            onClick={() => void handleReindex(doc)}
                          >
                            {busyId === doc.id ? "..." : "Reindex"}
                          </button>
                          <button
                            type="button"
                            className="btn btn-sm btn-danger"
                            disabled={busyId === doc.id}
                            onClick={() => void handleDelete(doc)}
                          >
                            Delete
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="pagination">
              <span>
                Showing {startItem}–{endItem} of {total}
              </span>
              <div className="row-actions">
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={skip === 0 || loading}
                  onClick={() => onPageChange(Math.max(0, skip - limit))}
                >
                  Previous
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={skip + limit >= total || loading}
                  onClick={() => onPageChange(skip + limit)}
                >
                  Next
                </button>
              </div>
            </div>
          </>
        )}
      </section>
    </div>
  );
}
