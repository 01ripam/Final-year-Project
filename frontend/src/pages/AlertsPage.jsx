import React, { useCallback, useEffect, useState } from "react";
import { Check, RefreshCw, Search } from "lucide-react";
import { formatTimestamp, nidsApi } from "../api/client";
import { ClassBadge, EmptyState, ErrorBanner, LoadingState, SeverityBadge } from "../components/Badges";

export function AlertsPage({ onExplainFlow, onDataChanged, lastWsEventAt }) {
  const [alerts, setAlerts] = useState([]);
  const [total, setTotal] = useState(0);
  const [severityRule, setSeverityRule] = useState("");
  const [severity, setSeverity] = useState("ALL");
  const [status, setStatus] = useState("ALL");
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const loadAlerts = useCallback(async () => {
    try {
      setError(null);
      const res = await nidsApi.getAlerts({ severity, status, search, limit: 100, offset: 0 });
      setAlerts(res.items || []);
      setTotal(res.total || 0);
      setSeverityRule(res.severity_rule || "");
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [severity, status, search]);

  useEffect(() => {
    loadAlerts();
  }, [loadAlerts, lastWsEventAt]);

  const handleAck = async (flowId) => {
    try {
      await nidsApi.acknowledgeAlert(flowId);
      await loadAlerts();
      await onDataChanged?.();
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <>
      <div className="notice-banner info">
        <div>
          <strong>Severity & Alert Policy:</strong> {severityRule || "Deterministic attack-class & confidence rules."} Alert acknowledgement is persisted directly in the backend store.
        </div>
        <button className="btn btn-sm" onClick={loadAlerts}>
          <RefreshCw size={13} />
          Refresh
        </button>
      </div>

      <ErrorBanner error={error} onRetry={loadAlerts} />

      <div className="card">
        <div className="toolbar">
          <div className="control-group">
            <div style={{ position: "relative", display: "flex", alignItems: "center" }}>
              <Search size={14} style={{ position: "absolute", left: 9, color: "var(--text-muted)" }} />
              <input
                className="input"
                style={{ paddingLeft: 28, width: 220 }}
                placeholder="Search IP, class, flow ID..."
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
            </div>

            <select className="select" value={severity} onChange={(e) => setSeverity(e.target.value)}>
              <option value="ALL">Severity: All</option>
              <option value="Critical">Critical</option>
              <option value="High">High</option>
              <option value="Medium">Medium</option>
              <option value="Low">Low</option>
            </select>

            <select className="select" value={status} onChange={(e) => setStatus(e.target.value)}>
              <option value="ALL">Status: All</option>
              <option value="Open">Open</option>
              <option value="Acknowledged">Acknowledged</option>
            </select>
          </div>

          <span className="mono" style={{ fontSize: 12, color: "var(--text-secondary)" }}>
            {total} malicious alert(s)
          </span>
        </div>

        {loading ? (
          <LoadingState />
        ) : alerts.length === 0 ? (
          <EmptyState
            title="No malicious alerts recorded"
            description="Only flows classified outside Normal generate security alerts. Replay flows or submit an attack-classified vector to view alerts."
          />
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Timestamp</th>
                  <th>Flow ID</th>
                  <th>Source → Destination</th>
                  <th>Attack Category</th>
                  <th>Severity</th>
                  <th>Confidence</th>
                  <th>Status</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {alerts.map((a) => (
                  <tr key={a.flow_id}>
                    <td className="mono">{formatTimestamp(a.inference_timestamp)}</td>
                    <td className="mono" title={a.flow_id}>
                      {a.flow_id.slice(0, 8)}
                    </td>
                    <td className="mono">
                      {a.src_ip}:{a.src_port} → {a.dst_ip}:{a.dst_port}
                    </td>
                    <td>
                      <ClassBadge predictedClass={a.predicted_class} />
                    </td>
                    <td>
                      <SeverityBadge severity={a.severity} />
                    </td>
                    <td className="mono">{(a.confidence * 100).toFixed(1)}%</td>
                    <td>
                      <span className={`badge ${a.alert_status === "Acknowledged" ? "badge-normal" : "badge-medium"}`}>
                        {a.alert_status}
                      </span>
                    </td>
                    <td>
                      <div className="control-group">
                        <button className="btn btn-sm" onClick={() => onExplainFlow(a.flow_id)}>
                          SHAP
                        </button>
                        {a.alert_status !== "Acknowledged" ? (
                          <button className="btn btn-sm btn-success" onClick={() => handleAck(a.flow_id)}>
                            <Check size={12} />
                            Acknowledge
                          </button>
                        ) : null}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </>
  );
}
