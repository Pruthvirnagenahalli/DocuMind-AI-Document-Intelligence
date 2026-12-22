import { useEffect, useRef, useState } from "react";
import {
  ApiError,
  deleteSummary,
  generateSummaryStream,
  getDocument,
  getDocumentChunks,
  listSummaries,
} from "../api/client";
import type {
  DocumentChunkResponse,
  DocumentDetailResponse,
  DocumentListItem,
  SummaryResponse,
  SummaryStreamEvent,
  SummaryType,
} from "../types/api";

interface InspectorViewProps {
  documents: DocumentListItem[];
  selectedDocumentId: string | null;
  onSelectDocument: (id: string) => void;
  onAskDocument: (id: string) => void;
}

type InspectorTab = "text" | "chunks" | "summaries";

export function InspectorView({
  documents,
  selectedDocumentId,
  onSelectDocument,
  onAskDocument,
}: InspectorViewProps) {
  const [tab, setTab] = useState<InspectorTab>("text");
  const [detail, setDetail] = useState<DocumentDetailResponse | null>(null);
  const [chunks, setChunks] = useState<DocumentChunkResponse[]>([]);
  const [pageFilter, setPageFilter] = useState<string>("");
  const [debouncedPageFilter, setDebouncedPageFilter] = useState<string>("");
  const [summaries, setSummaries] = useState<SummaryResponse[]>([]);
  const [summaryType, setSummaryType] = useState<SummaryType>("brief");
  const [loading, setLoading] = useState(false);
  const [loadingChunks, setLoadingChunks] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [streamingSummary, setStreamingSummary] = useState("");
  const [summaryNotice, setSummaryNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const summaryAbortRef = useRef<AbortController | null>(null);
  const summaryInFlightRef = useRef(false);

  useEffect(() => {
    return () => {
      summaryAbortRef.current?.abort();
    };
  }, []);

  // Debounce page-filter input so typing does not fire a request per keystroke.
  useEffect(() => {
    const trimmed = pageFilter.trim();
    if (!trimmed) {
      setDebouncedPageFilter("");
      return;
    }
    const timer = window.setTimeout(() => {
      setDebouncedPageFilter(trimmed);
    }, 250);
    return () => {
      window.clearTimeout(timer);
    };
  }, [pageFilter]);

  // Load document detail and summaries once per selected document.
  useEffect(() => {
    if (!selectedDocumentId) {
      setDetail(null);
      setChunks([]);
      setSummaries([]);
      return;
    }

    let cancelled = false;
    setLoading(true);
    setError(null);

    Promise.all([
      getDocument(selectedDocumentId),
      listSummaries(selectedDocumentId),
    ])
      .then(([docData, summaryData]) => {
        if (cancelled) return;
        setDetail(docData);
        setSummaries(summaryData);
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err instanceof ApiError ? err.detail : "Failed to load document.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [selectedDocumentId]);

  // Load chunks independently when document or debounced page filter changes.
  useEffect(() => {
    if (!selectedDocumentId) {
      setChunks([]);
      return;
    }

    let cancelled = false;
    setLoadingChunks(true);

    const parsedPage = debouncedPageFilter ? Number(debouncedPageFilter) : null;
    const validPage =
      parsedPage && Number.isInteger(parsedPage) && parsedPage > 0 ? parsedPage : null;

    getDocumentChunks(selectedDocumentId, validPage)
      .then((chunkData) => {
        if (!cancelled) setChunks(chunkData);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof ApiError ? err.detail : "Failed to load chunks.");
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingChunks(false);
      });

    return () => {
      cancelled = true;
    };
  }, [selectedDocumentId, debouncedPageFilter]);

  const handleStopSummary = () => {
    summaryAbortRef.current?.abort();
  };

  const handleGenerateSummary = async () => {
    if (!selectedDocumentId || summaryInFlightRef.current) return;

    summaryInFlightRef.current = true;
    const controller = new AbortController();
    summaryAbortRef.current = controller;

    setGenerating(true);
    setStreamingSummary("");
    setSummaryNotice(null);
    setError(null);

    let completedSummary: SummaryResponse | null = null;
    let streamError: string | null = null;

    const onEvent = (event: SummaryStreamEvent) => {
      if (event.type === "token") {
        setStreamingSummary((prev) => prev + event.content);
      } else if (event.type === "done") {
        completedSummary = event.summary;
      } else if (event.type === "error") {
        streamError = event.detail;
      }
    };

    try {
      await generateSummaryStream(selectedDocumentId, summaryType, {
        signal: controller.signal,
        onEvent,
      });

      if (streamError) {
        setError(streamError);
        return;
      }
      if (!completedSummary) {
        setError("Summary stream ended unexpectedly. Summary was not saved.");
        return;
      }
      setSummaries((prev) => [completedSummary!, ...prev]);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        setSummaryNotice("Summary generation stopped. Partial text was not saved.");
      } else {
        setError(
          err instanceof ApiError
            ? err.detail
            : "Failed to generate summary. Ensure Ollama is running.",
        );
      }
    } finally {
      summaryInFlightRef.current = false;
      summaryAbortRef.current = null;
      setGenerating(false);
      setStreamingSummary("");
    }
  };

  const handleDeleteSummary = async (summaryId: string) => {
    if (!selectedDocumentId) return;
    setError(null);
    try {
      await deleteSummary(selectedDocumentId, summaryId);
      setSummaries((prev) => prev.filter((s) => s.id !== summaryId));
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Failed to delete summary.");
    }
  };

  return (
    <section className="card">
      <div className="card-header">
        <div>
          <h2 className="card-title">Document Inspector &amp; Summaries</h2>
          <p className="card-subtitle">
            Inspect extracted text, page-aware chunks, and persisted summaries.
          </p>
        </div>
        {selectedDocumentId && (
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={() => onAskDocument(selectedDocumentId)}
          >
            Ask About This Document
          </button>
        )}
      </div>

      <div className="form-row" style={{ marginBottom: 14 }}>
        <div className="field field-grow">
          <label htmlFor="inspector-doc-select">Document</label>
          <select
            id="inspector-doc-select"
            className="select"
            value={selectedDocumentId ?? ""}
            onChange={(e) => {
              setPageFilter("");
              onSelectDocument(e.target.value);
            }}
          >
            <option value="">Select a document...</option>
            {documents.map((doc) => (
              <option key={doc.id} value={doc.id}>
                {doc.filename} ({doc.page_count}p, {doc.chunk_count} chunks)
              </option>
            ))}
          </select>
        </div>
      </div>

      {error && (
        <div className="alert alert-error" style={{ marginBottom: 12 }}>
          <span>{error}</span>
          <button type="button" className="btn btn-sm" onClick={() => setError(null)}>
            Dismiss
          </button>
        </div>
      )}

      {!selectedDocumentId ? (
        <div className="empty-state">
          <strong>Select a document to inspect</strong>
          Pick a document above or click Inspect from the Document Library.
        </div>
      ) : loading && !detail ? (
        <div className="empty-state">Loading document details...</div>
      ) : detail ? (
        <>
          <div className="meta-line" style={{ marginBottom: 12 }}>
            <span className="badge badge-neutral">
              {detail.file_type.replace(".", "").toUpperCase()}
            </span>
            <span
              className={`badge ${detail.status === "indexed" ? "badge-ok" : "badge-warn"}`}
            >
              {detail.status}
            </span>
            <span>{detail.page_count} page(s)</span>
            <span>{detail.chunk_count} chunk(s)</span>
            <span style={{ fontFamily: "var(--font-mono)", fontSize: 11 }}>
              SHA-256: {detail.content_sha256.slice(0, 12)}...
            </span>
          </div>

          <div className="tabs" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={tab === "text"}
              className={`tab-btn${tab === "text" ? " active" : ""}`}
              onClick={() => setTab("text")}
            >
              Extracted Text
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "chunks"}
              className={`tab-btn${tab === "chunks" ? " active" : ""}`}
              onClick={() => setTab("chunks")}
            >
              Chunks ({chunks.length})
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "summaries"}
              className={`tab-btn${tab === "summaries" ? " active" : ""}`}
              onClick={() => setTab("summaries")}
            >
              Summaries ({summaries.length})
            </button>
          </div>

          {tab === "text" && <pre className="pre-text">{detail.extracted_text}</pre>}

          {tab === "chunks" && (
            <div className="stack">
              <div className="form-row">
                <div className="field" style={{ maxWidth: 160 }}>
                  <label htmlFor="chunk-page-filter">Filter by page</label>
                  <input
                    id="chunk-page-filter"
                    type="number"
                    min={1}
                    max={detail.page_count}
                    className="input"
                    placeholder="All pages"
                    value={pageFilter}
                    onChange={(e) => setPageFilter(e.target.value)}
                  />
                </div>
                {pageFilter && (
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => setPageFilter("")}
                  >
                    Clear Filter
                  </button>
                )}
              </div>

              {loadingChunks ? (
                <div className="empty-state">Loading chunks...</div>
              ) : chunks.length === 0 ? (
                <div className="empty-state">No chunks match the selected page.</div>
              ) : (
                chunks.map((chunk) => (
                  <div key={chunk.id} className="chunk-card">
                    <div className="meta-line">
                      <span className="badge badge-neutral">Page {chunk.page_number}</span>
                      <span>Chunk #{chunk.chunk_index}</span>
                      <span>{chunk.word_count} words</span>
                    </div>
                    <p className="message-body">{chunk.chunk_text}</p>
                  </div>
                ))
              )}
            </div>
          )}

          {tab === "summaries" && (
            <div className="stack">
              <div className="form-row">
                <div className="field" style={{ maxWidth: 220 }}>
                  <label htmlFor="summary-type-select">Summary style</label>
                  <select
                    id="summary-type-select"
                    className="select"
                    value={summaryType}
                    onChange={(e) => setSummaryType(e.target.value as SummaryType)}
                  >
                    <option value="brief">Brief (3–5 sentences)</option>
                    <option value="detailed">Detailed</option>
                    <option value="bullet_points">Bullet Points</option>
                  </select>
                </div>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={generating}
                  onClick={() => void handleGenerateSummary()}
                >
                  {generating ? "Generating..." : "Generate Summary"}
                </button>
                {generating && (
                  <button
                    type="button"
                    className="btn btn-danger"
                    onClick={handleStopSummary}
                  >
                    Stop Generation
                  </button>
                )}
              </div>

              {summaryNotice && (
                <div className="alert alert-warn">
                  <span>{summaryNotice}</span>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => setSummaryNotice(null)}
                  >
                    Dismiss
                  </button>
                </div>
              )}

              {generating && (
                <div className="summary-card">
                  <div className="meta-line">
                    <span className="badge badge-neutral">Streaming</span>
                    <span>{summaryType.replace("_", " ")}</span>
                  </div>
                  <p
                    className="message-body"
                    style={streamingSummary ? undefined : { color: "var(--text-muted)" }}
                  >
                    {streamingSummary || "Preparing document summary with Ollama..."}
                  </p>
                </div>
              )}

              {summaries.length === 0 && !generating ? (
                <div className="empty-state">
                  <strong>No summaries yet</strong>
                  Generate a summary using the local Ollama model above.
                </div>
              ) : (
                summaries.map((summary) => (
                  <div key={summary.id} className="summary-card">
                    <div className="card-header" style={{ marginBottom: 8 }}>
                      <div className="meta-line" style={{ marginBottom: 0 }}>
                        <span className="badge badge-neutral">
                          {summary.summary_type.replace("_", " ")}
                        </span>
                        {summary.model_name && <span>Model: {summary.model_name}</span>}
                        <span>{new Date(summary.created_at).toLocaleString()}</span>
                      </div>
                      <button
                        type="button"
                        className="btn btn-sm btn-danger"
                        onClick={() => void handleDeleteSummary(summary.id)}
                      >
                        Delete
                      </button>
                    </div>
                    <p className="message-body">{summary.content}</p>
                  </div>
                ))
              )}
            </div>
          )}
        </>
      ) : null}
    </section>
  );
}
