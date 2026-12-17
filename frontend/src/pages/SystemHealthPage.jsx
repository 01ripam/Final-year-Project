import React, { useCallback, useEffect, useState } from "react";
import { CheckCircle2, HeartPulse, RefreshCw, XCircle } from "lucide-react";
import { formatTimestamp, nidsApi } from "../api/client";
import { ErrorBanner, LoadingState } from "../components/Badges";

export function SystemHealthPage() {
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const loadHealth = useCallback(async () => {
    try {
      setError(null);
      const res = await nidsApi.getSystemHealth();
      setHealth(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadHealth();
  }, [loadHealth]);

  if (loading && !health) return <LoadingState message="Probing backend subsystems..." />;

  const components = health?.components || [];
  const host = health?.host_metrics || {};

  return (
    <>
      <div className="toolbar">
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <span className={`status-pill ${health?.mode === "distributed" ? "ok" : "warn"}`}>
            <span className="dot" />
            Runtime Mode: {health?.mode || "unknown"}
          </span>
          <span className="mono" style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
            Last probed: {formatTimestamp(health?.checked_at)}
          </span>
        </div>
        <button className="btn btn-sm" onClick={loadHealth}>
          <RefreshCw size={13} />
          Probe Subsystems
        </button>
      </div>

      <ErrorBanner error={error} onRetry={loadHealth} />

      <div className="grid-3">
        {components.map((comp) => {
          const pillCls =
            comp.status === "healthy" ? "ok" : comp.status === "degraded" ? "warn" : "err";
          return (
            <div className="card" key={comp.id}>
              <div className="card-header">
                <h2 className="card-title">
                  <HeartPulse size={15} color="var(--accent)" />
                  {comp.name}
                </h2>
                <span className={`status-pill ${pillCls}`}>
                  <span className="dot" />
                  {comp.status}
                </span>
              </div>
              <div style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>{comp.detail}</div>
            </div>
          );
        })}
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Host Resource Utilization</h2>
              <div className="card-subtitle">Live telemetry from psutil on the backend host</div>
            </div>
          </div>
          {host.cpu_percent !== undefined ? (
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, marginBottom: 4 }}>
                  <span>CPU Utilization</span>
                  <span className="mono">{host.cpu_percent}%</span>
                </div>
                <div style={{ height: 8, background: "var(--bg-canvas)", borderRadius: 4, overflow: "hidden" }}>
                  <div style={{ width: `${host.cpu_percent}%`, height: "100%", background: "var(--accent)" }} />
                </div>
              </div>
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, marginBottom: 4 }}>
                  <span>Memory Usage</span>
                  <span className="mono">
                    {host.memory_used_gb} / {host.memory_total_gb} GB ({host.memory_percent}%)
                  </span>
                </div>
                <div style={{ height: 8, background: "var(--bg-canvas)", borderRadius: 4, overflow: "hidden" }}>
                  <div style={{ width: `${host.memory_percent}%`, height: "100%", background: "var(--normal)" }} />
                </div>
              </div>
            </div>
          ) : (
            <div style={{ color: "var(--text-muted)" }}>psutil host metrics unavailable.</div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Runtime Dependency Matrix</h2>
              <div className="card-subtitle">Verified Python packages and services</div>
            </div>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: 8 }}>
            {Object.entries(health?.dependencies || {}).map(([key, ok]) => (
              <div
                key={key}
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  padding: "7px 10px",
                  borderRadius: 6,
                  background: "var(--bg-canvas)",
                  border: "1px solid var(--border-subtle)",
                  fontSize: 12,
                }}
              >
                <span className="mono">{key}</span>
                {ok ? (
                  <CheckCircle2 size={14} color="var(--normal)" />
                ) : (
                  <XCircle size={14} color="var(--text-muted)" />
                )}
              </div>
            ))}
          </div>
        </div>
      </div>
    </>
  );
}
