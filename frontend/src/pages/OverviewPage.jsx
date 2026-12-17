import React from "react";
import {
  Activity,
  AlertTriangle,
  Database,
  Play,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Square,
  Trash2,
} from "lucide-react";
import { formatNumber, formatTimestamp } from "../api/client";
import { ClassBadge, EmptyState, LoadingState, SeverityBadge } from "../components/Badges";
import { ClassDistributionChart } from "../components/Charts";

export function OverviewPage({
  overview,
  loading,
  busyAction,
  onReplay,
  onToggleMonitor,
  onClear,
  onRefresh,
  onExplainFlow,
  onNavigate,
}) {
  if (loading && !overview) {
    return <LoadingState message="Loading overview telemetry from FastAPI backend..." />;
  }

  const total = overview?.total_flows_processed ?? 0;
  const normal = overview?.normal_count ?? 0;
  const malicious = overview?.malicious_count ?? 0;
  const rate = overview?.threat_detection_rate_pct ?? 0;
  const monitoring = overview?.monitoring || {};
  const recentAlerts = overview?.recent_alerts || [];
  const recentFlows = overview?.recent_flows || [];

  return (
    <>
      <div className="notice-banner info">
        <div>
          <strong>Data Provenance:</strong> Metrics below reflect real flows processed by{" "}
          <span className="mono">{overview?.active_model || "active model"}</span>. Live NIC
          capture (<span className="mono">scapy</span>) is{" "}
          {monitoring.live_nic_capture_available ? "available" : "not installed"}; dataset replay
          uses the project synthetic CICIDS2017 test split (
          <span className="mono">data/processed/test.parquet</span>).
        </div>
        <div className="control-group">
          <button
            className="btn btn-primary btn-sm"
            disabled={busyAction}
            onClick={() => onReplay(25)}
          >
            <Database size={13} />
            Replay 25 Flows
          </button>
          <button
            className={`btn btn-sm ${monitoring.active ? "btn-danger" : "btn-success"}`}
            disabled={busyAction}
            onClick={onToggleMonitor}
          >
            {monitoring.active ? <Square size={13} /> : <Play size={13} />}
            {monitoring.active ? "Stop Stream" : "Start Replay Stream"}
          </button>
          <button className="btn btn-sm" disabled={busyAction} onClick={onRefresh}>
            <RefreshCw size={13} />
            Refresh
          </button>
          <button className="btn btn-sm" disabled={busyAction || total === 0} onClick={onClear}>
            <Trash2 size={13} />
            Clear
          </button>
        </div>
      </div>

      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-top">
            <span>Total Flows Processed</span>
            <Activity size={15} color="var(--accent)" />
          </div>
          <div className="kpi-value">{formatNumber(total)}</div>
          <div className="kpi-meta">
            Avg inference latency: <span className="mono">{overview?.avg_inference_latency_ms ?? 0} ms</span>
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-top">
            <span>Normal Traffic</span>
            <ShieldCheck size={15} color="var(--normal)" />
          </div>
          <div className="kpi-value" style={{ color: "var(--normal)" }}>
            {formatNumber(normal)}
          </div>
          <div className="kpi-meta">
            {total > 0 ? `${((normal / total) * 100).toFixed(1)}% of processed flows` : "No flows processed yet"}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-top">
            <span>Malicious Traffic</span>
            <AlertTriangle size={15} color="var(--critical)" />
          </div>
          <div className="kpi-value" style={{ color: malicious > 0 ? "var(--critical)" : "var(--text-primary)" }}>
            {formatNumber(malicious)}
          </div>
          <div className="kpi-meta">Flows classified outside Normal</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-top">
            <span>Threat Detection Rate</span>
            <Sparkles size={15} color="var(--warning)" />
          </div>
          <div className="kpi-value">{rate}%</div>
          <div className="kpi-meta">
            Status: <span className="mono">{monitoring.active ? "Streaming Replay" : "Standby"}</span>
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Traffic Classification Distribution</h2>
              <div className="card-subtitle">7-class breakdown of processed flows</div>
            </div>
            <button className="btn btn-sm" onClick={() => onNavigate("analytics")}>
              Full Analytics
            </button>
          </div>
          {total > 0 ? (
            <ClassDistributionChart distribution={overview.class_distribution} />
          ) : (
            <EmptyState
              title="No flows processed yet"
              description="Replay flows from data/processed/test.parquet or submit a flow via Threat Detection / POST /predict to populate classification charts."
              action={
                <button className="btn btn-primary btn-sm" onClick={() => onReplay(25)}>
                  Replay 25 Synthetic Flows
                </button>
              }
            />
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Recent Security Alerts</h2>
              <div className="card-subtitle">Malicious classifications recorded by backend</div>
            </div>
            <button className="btn btn-sm" onClick={() => onNavigate("alerts")}>
              All Alerts
            </button>
          </div>
          {recentAlerts.length > 0 ? (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Time</th>
                    <th>Source → Dest</th>
                    <th>Class</th>
                    <th>Severity</th>
                    <th>Conf</th>
                    <th></th>
                  </tr>
                </thead>
                <tbody>
                  {recentAlerts.map((a) => (
                    <tr key={a.flow_id}>
                      <td className="mono">{formatTimestamp(a.inference_timestamp)}</td>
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
                        <button
                          className="btn btn-sm"
                          onClick={() => onExplainFlow(a.flow_id)}
                        >
                          SHAP
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <EmptyState
              title="No malicious alerts recorded"
              description={
                total === 0
                  ? "No network flows have been processed yet."
                  : `All ${total} processed flows were classified as Normal by ${overview?.active_model}.`
              }
            />
          )}
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Recent Network Activity</h2>
            <div className="card-subtitle">Latest 10 flows classified by ML inference</div>
          </div>
          <button className="btn btn-sm" onClick={() => onNavigate("live")}>
            Open Live Monitor
          </button>
        </div>
        {recentFlows.length > 0 ? (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Flow ID</th>
                  <th>Source</th>
                  <th>Destination</th>
                  <th>Proto</th>
                  <th>Packets</th>
                  <th>Class</th>
                  <th>Confidence</th>
                  <th>Source Tag</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {recentFlows.map((f) => (
                  <tr key={f.flow_id}>
                    <td className="mono">{formatTimestamp(f.inference_timestamp)}</td>
                    <td className="mono" title={f.flow_id}>
                      {f.flow_id.slice(0, 8)}
                    </td>
                    <td className="mono">
                      {f.src_ip}:{f.src_port}
                    </td>
                    <td className="mono">
                      {f.dst_ip}:{f.dst_port}
                    </td>
                    <td className="mono">{f.protocol_name}</td>
                    <td className="mono">{f.total_packets}</td>
                    <td>
                      <ClassBadge predictedClass={f.predicted_class} />
                    </td>
                    <td className="mono">{(f.confidence * 100).toFixed(1)}%</td>
                    <td>
                      <span className="badge badge-muted">
                        {f.data_source === "synthetic_test_parquet" ? "Synthetic Replay" : "API Predict"}
                      </span>
                    </td>
                    <td>
                      <button
                        className="btn btn-sm"
                        onClick={() => onExplainFlow(f.flow_id)}
                      >
                        Explain
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState
            title="No recent network activity"
            description="Start the dataset replay stream or replay a batch of flows to observe live ML predictions."
          />
        )}
      </div>
    </>
  );
}
