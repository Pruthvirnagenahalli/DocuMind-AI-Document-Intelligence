import { useState, type FormEvent } from "react";
import { ApiError, semanticSearch } from "../api/client";
import type { DocumentListItem, SearchResultItem } from "../types/api";

interface SearchViewProps {
  documents: DocumentListItem[];
  onInspectDocument: (documentId: string) => void;
}

export function SearchView({ documents, onInspectDocument }: SearchViewProps) {
  const [query, setQuery] = useState("");
  const [documentId, setDocumentId] = useState("");
  const [pageNumber, setPageNumber] = useState("");
  const [topK, setTopK] = useState("5");
  const [results, setResults] = useState<SearchResultItem[]>([]);
  const [lastQuery, setLastQuery] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSearch = async (e: FormEvent) => {
    e.preventDefault();
    const cleaned = query.trim();
    if (!cleaned) return;

    setLoading(true);
    setError(null);
    try {
      const parsedPage = pageNumber.trim() ? Number(pageNumber) : null;
      const parsedTopK = Number(topK) || 5;
      const data = await semanticSearch({
        query: cleaned,
        top_k: Math.min(Math.max(parsedTopK, 1), 50),
        document_id: documentId || null,
        page_number: parsedPage && parsedPage > 0 ? parsedPage : null,
      });
      setResults(data.results);
      setLastQuery(data.query);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Semantic search failed.");
      setResults([]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="stack">
      <section className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Semantic Search</h2>
            <p className="card-subtitle">
              Search indexed document chunks using BAAI/bge-small-en-v1.5 cosine similarity.
            </p>
          </div>
        </div>

        <form onSubmit={(e) => void handleSearch(e)} className="stack">
          <div className="form-row">
            <div className="field field-grow">
              <label htmlFor="search-query">Search query</label>
              <input
                id="search-query"
                type="text"
                className="input"
                placeholder="e.g. student membership fee or computer workshop schedule"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
            </div>
            <div className="field" style={{ maxWidth: 220 }}>
              <label htmlFor="search-doc">Document scope</label>
              <select
                id="search-doc"
                className="select"
                value={documentId}
                onChange={(e) => setDocumentId(e.target.value)}
              >
                <option value="">All documents</option>
                {documents.map((doc) => (
                  <option key={doc.id} value={doc.id}>
                    {doc.filename}
                  </option>
                ))}
              </select>
            </div>
            <div className="field" style={{ maxWidth: 110 }}>
              <label htmlFor="search-page">Page</label>
              <input
                id="search-page"
                type="number"
                min={1}
                className="input"
                placeholder="Any"
                value={pageNumber}
                onChange={(e) => setPageNumber(e.target.value)}
              />
            </div>
            <div className="field" style={{ maxWidth: 90 }}>
              <label htmlFor="search-topk">Top K</label>
              <input
                id="search-topk"
                type="number"
                min={1}
                max={50}
                className="input"
                value={topK}
                onChange={(e) => setTopK(e.target.value)}
              />
            </div>
            <button
              type="submit"
              className="btn btn-primary"
              disabled={loading || !query.trim()}
            >
              {loading ? "Searching..." : "Search"}
            </button>
          </div>
        </form>

        {error && (
          <div className="alert alert-error" style={{ marginTop: 12 }}>
            <span>{error}</span>
          </div>
        )}
      </section>

      <section className="card">
        <div className="card-header">
          <h3 className="card-title">
            {lastQuery ? `Results for "${lastQuery}"` : "Search Results"}
          </h3>
          {lastQuery && (
            <span className="card-subtitle">
              {results.length} match{results.length === 1 ? "" : "es"}
            </span>
          )}
        </div>

        {loading ? (
          <div className="empty-state">Searching vector index...</div>
        ) : !lastQuery ? (
          <div className="empty-state">
            <strong>Enter a query to search</strong>
            Results are ranked by cosine similarity and verified against PostgreSQL.
          </div>
        ) : results.length === 0 ? (
          <div className="empty-state">
            <strong>No matching chunks found</strong>
            Try broader terms or clear the document/page filter.
          </div>
        ) : (
          <div className="stack">
            {results.map((item) => (
              <div key={item.chunk_id} className="result-card">
                <div className="meta-line">
                  <strong>{item.filename}</strong>
                  <span className="badge badge-neutral">Page {item.page_number}</span>
                  <span>Chunk #{item.chunk_index}</span>
                  <span className="badge badge-ok">
                    Score {(item.score * 100).toFixed(1)}%
                  </span>
                  <button
                    type="button"
                    className="btn btn-sm"
                    style={{ marginLeft: "auto" }}
                    onClick={() => onInspectDocument(item.document_id)}
                  >
                    Inspect Document
                  </button>
                </div>
                <p className="message-body">{item.chunk_text}</p>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
