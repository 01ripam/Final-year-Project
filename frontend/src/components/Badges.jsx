import React from "react";
import { AlertCircle, Database, Loader2 } from "lucide-react";

export function ClassBadge({ predictedClass }) {
  const isNormal = predictedClass === "Normal";
  const cls = isNormal
    ? "badge badge-normal"
    : predictedClass === "DDoS" || predictedClass === "Botnet"
    ? "badge badge-critical"
    : predictedClass === "DoS" || predictedClass === "Brute Force"
    ? "badge badge-high"
    : "badge badge-medium";
  return <span className={cls}>{predictedClass}</span>;
}

export function SeverityBadge({ severity }) {
  const s = (severity || "None").toLowerCase();
  const cls =
    s === "critical"
      ? "badge badge-critical"
      : s === "high"
      ? "badge badge-high"
      : s === "medium"
      ? "badge badge-medium"
      : s === "low"
      ? "badge badge-low"
      : "badge badge-muted";
  return <span className={cls}>{severity || "None"}</span>;
}

export function EmptyState({ title, description, action }) {
  return (
    <div className="empty-state">
      <Database size={26} style={{ opacity: 0.6 }} />
      <div style={{ fontWeight: 600, color: "var(--text-primary)" }}>{title}</div>
      <div style={{ maxWidth: 480, fontSize: 12.5 }}>{description}</div>
      {action ? <div style={{ marginTop: 6 }}>{action}</div> : null}
    </div>
  );
}

export function LoadingState({ message = "Loading live backend data..." }) {
  return (
    <div className="empty-state">
      <Loader2 size={24} className="spin" />
      <div>{message}</div>
    </div>
  );
}

export function ErrorBanner({ error, onRetry }) {
  if (!error) return null;
  return (
    <div className="notice-banner err">
      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
        <AlertCircle size={16} />
        <span>Backend error: {error}</span>
      </div>
      {onRetry ? (
        <button className="btn btn-sm" onClick={onRetry}>
          Retry
        </button>
      ) : null}
    </div>
  );
}
