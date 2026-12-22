import { useEffect, useRef, useState, type FormEvent } from "react";
import {
  ApiError,
  askDocumentQuestionStream,
  askQuestionStream,
  deleteChatSession,
  listChatMessages,
  listChatSessions,
} from "../api/client";
import type {
  AskResponse,
  ChatMessageResponse,
  ChatSessionResponse,
  DocumentListItem,
  RagStreamEvent,
} from "../types/api";

interface ChatViewProps {
  documents: DocumentListItem[];
  scopedDocumentId: string | null;
  onChangeScopedDocument: (id: string | null) => void;
  onInspectDocument: (documentId: string) => void;
}

export function ChatView({
  documents,
  scopedDocumentId,
  onChangeScopedDocument,
  onInspectDocument,
}: ChatViewProps) {
  const [sessions, setSessions] = useState<ChatSessionResponse[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessageResponse[]>([]);
  const [question, setQuestion] = useState("");
  const [pageNumber, setPageNumber] = useState("");
  const [loadingSessions, setLoadingSessions] = useState(false);
  const [loadingMessages, setLoadingMessages] = useState(false);
  const [sending, setSending] = useState(false);
  const [streamingQuestion, setStreamingQuestion] = useState<string | null>(null);
  const [streamingAnswer, setStreamingAnswer] = useState("");
  const [streamingStatus, setStreamingStatus] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [lastMeta, setLastMeta] = useState<{
    usedLlm: boolean;
    insufficient: boolean;
    modelName: string | null;
  } | null>(null);
  const skipNextFetchRef = useRef<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const inFlightRef = useRef(false);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const loadSessions = async () => {
    setLoadingSessions(true);
    try {
      const data = await listChatSessions(null);
      setSessions(data);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Failed to load chat sessions.");
    } finally {
      setLoadingSessions(false);
    }
  };

  useEffect(() => {
    void loadSessions();
  }, []);

  useEffect(() => {
    if (!activeSessionId) {
      setMessages([]);
      return;
    }

    // Avoid redundant fetch when messages were just appended locally from /ask.
    if (skipNextFetchRef.current === activeSessionId) {
      skipNextFetchRef.current = null;
      return;
    }

    let cancelled = false;
    setLoadingMessages(true);
    setError(null);
    listChatMessages(activeSessionId)
      .then((data) => {
        if (!cancelled) setMessages(data);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof ApiError ? err.detail : "Failed to load messages.");
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingMessages(false);
      });

    return () => {
      cancelled = true;
    };
  }, [activeSessionId]);

  const handleStop = () => {
    abortRef.current?.abort();
  };

  const handleNewChat = () => {
    abortRef.current?.abort();
    setActiveSessionId(null);
    setMessages([]);
    setLastMeta(null);
    setNotice(null);
    setError(null);
  };

  const handleDeleteSession = async (sessionId: string) => {
    setError(null);
    try {
      await deleteChatSession(sessionId);
      setSessions((prev) => prev.filter((s) => s.id !== sessionId));
      if (activeSessionId === sessionId) {
        handleNewChat();
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Failed to delete session.");
    }
  };

  const handleSend = async (e: FormEvent) => {
    e.preventDefault();
    const cleaned = question.trim();
    if (!cleaned || inFlightRef.current) return;

    inFlightRef.current = true;
    const controller = new AbortController();
    abortRef.current = controller;

    setSending(true);
    setStreamingQuestion(cleaned);
    setStreamingAnswer("");
    setStreamingStatus("Retrieving relevant passages...");
    setNotice(null);
    setError(null);
    setQuestion("");

    const parsedPage = pageNumber.trim() ? Number(pageNumber) : null;
    const validPage = parsedPage && parsedPage > 0 ? parsedPage : null;

    let donePayload: AskResponse | null = null;
    let streamError: string | null = null;

    const onEvent = (event: RagStreamEvent) => {
      if (event.type === "meta") {
        setLastMeta({
          usedLlm: event.used_llm,
          insufficient: event.insufficient_context,
          modelName: event.model_name,
        });
        setStreamingStatus(
          event.insufficient_context
            ? "No sufficiently relevant passages found."
            : `Generating with ${event.model_name ?? "Ollama"}...`,
        );
      } else if (event.type === "token") {
        setStreamingAnswer((prev) => prev + event.content);
      } else if (event.type === "done") {
        donePayload = event;
      } else if (event.type === "error") {
        streamError = event.detail;
      }
    };

    try {
      if (scopedDocumentId) {
        await askDocumentQuestionStream(
          scopedDocumentId,
          {
            question: cleaned,
            session_id: activeSessionId,
            page_number: validPage,
          },
          { signal: controller.signal, onEvent },
        );
      } else {
        await askQuestionStream(
          {
            question: cleaned,
            session_id: activeSessionId,
            page_number: validPage,
          },
          { signal: controller.signal, onEvent },
        );
      }

      if (streamError) {
        setQuestion(cleaned);
        setError(streamError);
        return;
      }

      if (!donePayload) {
        setQuestion(cleaned);
        setError("Stream ended unexpectedly before completion. Message was not saved.");
        return;
      }

      const res: AskResponse = donePayload;
      setLastMeta({
        usedLlm: res.used_llm,
        insufficient: res.insufficient_context,
        modelName: res.model_name,
      });

      const nowIso = new Date().toISOString();
      const assistantIso = new Date(Date.now() + 1).toISOString();
      const newPair: ChatMessageResponse[] = [
        {
          id: res.user_message_id,
          session_id: res.session_id,
          role: "user",
          content: res.question,
          citations: null,
          created_at: nowIso,
        },
        {
          id: res.assistant_message_id,
          session_id: res.session_id,
          role: "assistant",
          content: res.answer,
          citations: res.citations,
          created_at: assistantIso,
        },
      ];

      setMessages((prev) =>
        activeSessionId === res.session_id ? [...prev, ...newPair] : newPair,
      );

      if (activeSessionId !== res.session_id) {
        skipNextFetchRef.current = res.session_id;
        setActiveSessionId(res.session_id);
      }

      setSessions((prev) => {
        const existing = prev.find((s) => s.id === res.session_id);
        const updated: ChatSessionResponse = existing
          ? { ...existing, updated_at: assistantIso }
          : {
              id: res.session_id,
              document_id: scopedDocumentId,
              title: res.question.slice(0, 80),
              created_at: nowIso,
              updated_at: assistantIso,
            };
        return [updated, ...prev.filter((s) => s.id !== res.session_id)];
      });
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        setQuestion(cleaned);
        setNotice("Generation stopped. The partial response was not saved.");
      } else {
        setQuestion(cleaned);
        setError(
          err instanceof ApiError
            ? err.detail
            : "Unable to get an answer. Check that Ollama and the backend are running.",
        );
      }
    } finally {
      inFlightRef.current = false;
      abortRef.current = null;
      setSending(false);
      setStreamingQuestion(null);
      setStreamingAnswer("");
      setStreamingStatus(null);
    }
  };

  const docNameById = new Map(documents.map((d) => [d.id, d.filename]));

  return (
    <div className="chat-layout">
      <aside className="card">
        <div className="card-header">
          <h2 className="card-title">Chat Sessions</h2>
          <button type="button" className="btn btn-sm btn-primary" onClick={handleNewChat}>
            New Chat
          </button>
        </div>

        {loadingSessions && sessions.length === 0 ? (
          <div className="empty-state">Loading sessions...</div>
        ) : sessions.length === 0 ? (
          <div className="empty-state">
            <strong>No conversations yet</strong>
            Ask a question to start a session.
          </div>
        ) : (
          <div className="session-list">
            {sessions.map((session) => (
              <div
                key={session.id}
                className={`session-item${session.id === activeSessionId ? " active" : ""}`}
              >
                <button
                  type="button"
                  className="session-btn"
                  onClick={() => {
                    skipNextFetchRef.current = null;
                    setActiveSessionId(session.id);
                    onChangeScopedDocument(session.document_id);
                    setLastMeta(null);
                  }}
                >
                  <div className="session-title">{session.title || "Untitled Chat"}</div>
                  <div className="session-meta">
                    {session.document_id
                      ? docNameById.get(session.document_id) ?? "Scoped doc"
                      : "All documents"}
                  </div>
                </button>
                <button
                  type="button"
                  className="btn btn-sm btn-danger"
                  aria-label="Delete chat session"
                  onClick={() => void handleDeleteSession(session.id)}
                >
                  ×
                </button>
              </div>
            ))}
          </div>
        )}
      </aside>

      <section className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Grounded AI Chat</h2>
            <p className="card-subtitle">
              Answers are strictly grounded in indexed chunks with verified source citations.
            </p>
          </div>
          {lastMeta && (
            <div className="meta-line" style={{ marginBottom: 0 }}>
              {lastMeta.insufficient ? (
                <span className="badge badge-warn">Insufficient Context (LLM Skipped)</span>
              ) : (
                <span className="badge badge-ok">
                  {lastMeta.modelName ?? "Ollama"}
                </span>
              )}
            </div>
          )}
        </div>

        {notice && (
          <div className="alert alert-warn" style={{ marginBottom: 12 }}>
            <span>{notice}</span>
            <button type="button" className="btn btn-sm" onClick={() => setNotice(null)}>
              Dismiss
            </button>
          </div>
        )}

        {error && (
          <div className="alert alert-error" style={{ marginBottom: 12 }}>
            <span>{error}</span>
            <button type="button" className="btn btn-sm" onClick={() => setError(null)}>
              Dismiss
            </button>
          </div>
        )}

        <div className="chat-thread" aria-live="polite">
          {loadingMessages ? (
            <div className="empty-state">Loading conversation...</div>
          ) : messages.length === 0 && !sending ? (
            <div className="empty-state">
              <strong>Ask a question about your documents</strong>
              Questions outside the indexed content are refused without calling Ollama.
            </div>
          ) : (
            messages.map((msg) => {
              const hasCitations = msg.citations && msg.citations.length > 0;
              const isInsufficient =
                msg.role === "assistant" && (!msg.citations || msg.citations.length === 0);

              return (
                <div
                  key={msg.id}
                  className={`message ${msg.role === "user" ? "message-user" : "message-assistant"}`}
                >
                  <div className="message-role">
                    <span>{msg.role === "user" ? "You" : "DocuMind"}</span>
                    {isInsufficient && (
                      <span className="badge badge-warn">No Matching Sources</span>
                    )}
                  </div>
                  <p className="message-body">{msg.content}</p>

                  {hasCitations && (
                    <div className="citations-box">
                      <div style={{ fontSize: 11, fontWeight: 600, color: "var(--text-muted)" }}>
                        VERIFIED SOURCES
                      </div>
                      {msg.citations!.map((cite) => (
                        <div key={cite.chunk_id} className="citation-item">
                          <div className="meta-line" style={{ marginBottom: 4 }}>
                            <strong>[Source {cite.source_index}]</strong>
                            <span>{cite.filename}</span>
                            <span className="badge badge-neutral">
                              Page {cite.page_number}
                            </span>
                            <span>Chunk #{cite.chunk_index}</span>
                            <span className="badge badge-ok">
                              {(cite.score * 100).toFixed(1)}%
                            </span>
                            <button
                              type="button"
                              className="btn btn-sm"
                              style={{ marginLeft: "auto" }}
                              onClick={() => onInspectDocument(cite.document_id)}
                            >
                              Open
                            </button>
                          </div>
                          <div style={{ color: "var(--text-muted)" }}>{cite.excerpt}</div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              );
            })
          )}
          {sending && (
            <>
              {streamingQuestion && (
                <div className="message message-user">
                  <div className="message-role">You</div>
                  <p className="message-body">{streamingQuestion}</p>
                </div>
              )}
              <div className="message message-assistant">
                <div className="message-role">
                  <span>DocuMind</span>
                  <span className="badge badge-neutral">Streaming</span>
                </div>
                <p
                  className="message-body"
                  style={streamingAnswer ? undefined : { color: "var(--text-muted)" }}
                >
                  {streamingAnswer || streamingStatus || "Generating response..."}
                </p>
              </div>
            </>
          )}
        </div>

        <form onSubmit={(e) => void handleSend(e)} className="chat-composer">
          <div className="form-row">
            <div className="field field-grow">
              <label htmlFor="chat-doc-scope">Document scope</label>
              <select
                id="chat-doc-scope"
                className="select"
                value={scopedDocumentId ?? ""}
                disabled={activeSessionId !== null}
                onChange={(e) => onChangeScopedDocument(e.target.value || null)}
              >
                <option value="">All indexed documents</option>
                {documents.map((doc) => (
                  <option key={doc.id} value={doc.id}>
                    {doc.filename}
                  </option>
                ))}
              </select>
            </div>
            <div className="field" style={{ maxWidth: 110 }}>
              <label htmlFor="chat-page-scope">Page filter</label>
              <input
                id="chat-page-scope"
                type="number"
                min={1}
                className="input"
                placeholder="Any"
                value={pageNumber}
                onChange={(e) => setPageNumber(e.target.value)}
              />
            </div>
          </div>

          <div className="form-row">
            <div className="field field-grow">
              <label htmlFor="chat-question">Question</label>
              <textarea
                id="chat-question"
                className="textarea"
                rows={2}
                placeholder="Ask a question grounded in your uploaded documents..."
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    void handleSend(e);
                  }
                }}
              />
            </div>
            <div className="row-actions">
              {sending && (
                <button
                  type="button"
                  className="btn btn-danger"
                  onClick={handleStop}
                >
                  Stop Generation
                </button>
              )}
              <button
                type="submit"
                className="btn btn-primary"
                disabled={sending || !question.trim()}
              >
                {sending ? "Generating..." : "Send"}
              </button>
            </div>
          </div>
        </form>
      </section>
    </div>
  );
}
