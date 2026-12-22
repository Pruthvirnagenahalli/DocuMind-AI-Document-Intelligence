import { useCallback, useEffect, useState } from "react";
import {
  ApiError,
  fetchAllHealth,
  listDocuments,
  type HealthSnapshot,
} from "./api/client";
import { ChatView } from "./components/ChatView";
import { DocumentsView } from "./components/DocumentsView";
import { HealthBar } from "./components/HealthBar";
import { InspectorView } from "./components/InspectorView";
import { SearchView } from "./components/SearchView";
import type { DocumentListItem } from "./types/api";

type ViewKey = "documents" | "inspector" | "chat" | "search";

const PAGE_LIMIT = 20;

const VIEW_TITLES: Record<ViewKey, string> = {
  documents: "Documents",
  inspector: "Document Inspector",
  chat: "Grounded AI Chat",
  search: "Semantic Search",
};

export default function App() {
  const [view, setView] = useState<ViewKey>("documents");
  const [health, setHealth] = useState<HealthSnapshot | null>(null);
  const [healthLoading, setHealthLoading] = useState(false);

  const [documents, setDocuments] = useState<DocumentListItem[]>([]);
  const [totalDocs, setTotalDocs] = useState(0);
  const [skip, setSkip] = useState(0);
  const [docsLoading, setDocsLoading] = useState(false);
  const [docsError, setDocsError] = useState<string | null>(null);

  const [inspectedDocId, setInspectedDocId] = useState<string | null>(null);
  const [chatScopedDocId, setChatScopedDocId] = useState<string | null>(null);

  const refreshHealth = useCallback(async () => {
    setHealthLoading(true);
    try {
      const snapshot = await fetchAllHealth();
      setHealth(snapshot);
    } finally {
      setHealthLoading(false);
    }
  }, []);

  const refreshDocuments = useCallback(
    async (targetSkip = skip) => {
      setDocsLoading(true);
      setDocsError(null);
      try {
        const res = await listDocuments(targetSkip, PAGE_LIMIT);
        setDocuments(res.items);
        setTotalDocs(res.total);
        if (inspectedDocId && !res.items.some((d) => d.id === inspectedDocId) && res.total === 0) {
          setInspectedDocId(null);
        }
      } catch (err) {
        setDocsError(
          err instanceof ApiError
            ? err.detail
            : "Unable to load documents. Check that the FastAPI backend is running.",
        );
      } finally {
        setDocsLoading(false);
      }
    },
    [skip, inspectedDocId],
  );

  useEffect(() => {
    void refreshHealth();
  }, [refreshHealth]);

  useEffect(() => {
    void refreshDocuments(skip);
  }, [skip, refreshDocuments]);

  const handleInspect = (documentId: string) => {
    setInspectedDocId(documentId);
    setView("inspector");
  };

  const handleAskDocument = (documentId: string) => {
    setChatScopedDocId(documentId);
    setView("chat");
  };

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <h1 className="brand-title">DocuMind</h1>
          <p className="brand-subtitle">Document Intelligence</p>
        </div>

        <nav className="nav-list" aria-label="Main navigation">
          <button
            type="button"
            className={`nav-item${view === "documents" ? " active" : ""}`}
            onClick={() => setView("documents")}
          >
            <span>Documents</span>
            <span className="badge badge-neutral">{totalDocs}</span>
          </button>
          <button
            type="button"
            className={`nav-item${view === "inspector" ? " active" : ""}`}
            onClick={() => setView("inspector")}
          >
            <span>Inspector</span>
          </button>
          <button
            type="button"
            className={`nav-item${view === "chat" ? " active" : ""}`}
            onClick={() => setView("chat")}
          >
            <span>AI Chat</span>
          </button>
          <button
            type="button"
            className={`nav-item${view === "search" ? " active" : ""}`}
            onClick={() => setView("search")}
          >
            <span>Search</span>
          </button>
        </nav>

        <div className="sidebar-footer">
          Local stack: FastAPI · PostgreSQL 19 · ChromaDB · BGE-small · Ollama
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <h2 className="topbar-title">{VIEW_TITLES[view]}</h2>
          <HealthBar
            health={health}
            loading={healthLoading}
            onRefresh={() => void refreshHealth()}
          />
        </header>

        <main className="content">
          {docsError && (
            <div className="alert alert-error">
              <span>{docsError}</span>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => void refreshDocuments(skip)}
              >
                Retry
              </button>
            </div>
          )}

          {view === "documents" && (
            <DocumentsView
              documents={documents}
              total={totalDocs}
              skip={skip}
              limit={PAGE_LIMIT}
              loading={docsLoading}
              onPageChange={setSkip}
              onRefresh={async () => {
                await Promise.all([refreshDocuments(skip), refreshHealth()]);
              }}
              onDocumentUploaded={async () => {
                setSkip(0);
                await Promise.all([refreshDocuments(0), refreshHealth()]);
              }}
              onDocumentDeleted={async (deletedId) => {
                if (inspectedDocId === deletedId) setInspectedDocId(null);
                if (chatScopedDocId === deletedId) setChatScopedDocId(null);
                const nextSkip = documents.length === 1 && skip > 0 ? Math.max(0, skip - PAGE_LIMIT) : skip;
                setSkip(nextSkip);
                await Promise.all([refreshDocuments(nextSkip), refreshHealth()]);
              }}
              onInspect={handleInspect}
              onAskDocument={handleAskDocument}
            />
          )}

          {view === "inspector" && (
            <InspectorView
              documents={documents}
              selectedDocumentId={inspectedDocId}
              onSelectDocument={setInspectedDocId}
              onAskDocument={handleAskDocument}
            />
          )}

          {view === "chat" && (
            <ChatView
              documents={documents}
              scopedDocumentId={chatScopedDocId}
              onChangeScopedDocument={setChatScopedDocId}
              onInspectDocument={handleInspect}
            />
          )}

          {view === "search" && (
            <SearchView
              documents={documents}
              onInspectDocument={handleInspect}
            />
          )}
        </main>
      </div>
    </div>
  );
}
