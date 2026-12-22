import type { HealthSnapshot } from "../api/client";

interface HealthBarProps {
  health: HealthSnapshot | null;
  loading: boolean;
  onRefresh: () => void;
}

export function HealthBar({ health, loading, onRefresh }: HealthBarProps) {
  const pillClass = (ok?: boolean) =>
    !health ? "health-pill pending" : ok ? "health-pill ok" : "health-pill bad";

  return (
    <div className="health-bar" aria-label="System health status">
      <span className={pillClass(health?.api.ok)}>
        <span className="dot" />
        {health ? health.api.label : "Checking API"}
      </span>
      <span className={pillClass(health?.db.ok)}>
        <span className="dot" />
        {health ? health.db.label : "Checking DB"}
      </span>
      <span className={pillClass(health?.vector.ok)}>
        <span className="dot" />
        {health ? health.vector.label : "Checking ChromaDB"}
      </span>
      <span className={pillClass(health?.llm.ok)}>
        <span className="dot" />
        {health ? health.llm.label : "Checking Ollama"}
      </span>
      <button
        type="button"
        className="btn btn-sm"
        onClick={onRefresh}
        disabled={loading}
      >
        {loading ? "Refreshing..." : "Refresh"}
      </button>
    </div>
  );
}
