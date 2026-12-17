import React, { useCallback, useEffect, useState } from "react";
import { ChevronLeft, ChevronRight, Database, Play, RefreshCw, Search, Square } from "lucide-react";
import { formatBytes, formatTimestamp, nidsApi } from "../api/client";
import { ClassBadge, EmptyState, ErrorBanner, LoadingState } from "../components/Badges";

const CLASSES = ["ALL", "Normal", "DoS", "DDoS", "Port Scan", "Brute Force", "Botnet", "Web Attack"];
const PROTOCOLS = ["ALL", "TCP", "UDP", "ICMP"];
const PAGE_SIZE = 20;

export function LiveMonitoringPage({
  monitoring,
  wsStatus,
  busyAction,
  onToggleMonitor,
  onReplay,
  onExplainFlow,
  lastWsEventAt,
}) {
  const [flows, setFlows] = useState([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [classFilter, setClassFilter] = useState("ALL");
  const [protoFilter, setProtoFilter] = useState("ALL");
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const loadFlows = useCallback(async () => {
    try {
      setError(null);
      const res = await nidsApi.getFlows({
        predicted_class: classFilter,
        protocol: protoFilter,
        search,
        limit: PAGE_SIZE,
        offset,
      });
      setFlows(res.items || []);
      setTotal(res.total || 0);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [classFilter, protoFilter, search, offset]);

  useEffect(() => {
    loadFlows();
  }, [loadFlows, lastWsEventAt]);

  return (
    <>
      <div className="toolbar card" style={{ flexDirection: "row" }}>
        <div className="control-group">
          <span className={`status-pill ${wsStatus === "connected" ? "ok" : "warn"}`}>
            <span className="dot" />
            WebSocket: {wsStatus}
          </span>
          <span className={`status-pill ${monitoring?.active ? "info" : ""}`}>
            <span className="dot" />
            {monitoring?.active ? "Dataset Replay Streaming" : "Stream Paused"}
          </span>
        </div>

        <div className="control-group">
          <button
            className={`btn btn-sm ${monitoring?.active ? "btn-danger" : "btn-success"}`}
            disabled={busyAction}
            onClick={onToggleMonitor}
          >
            {monitoring?.active ? <Square size={13} /> : <Play size={13} />}
            {monitoring?.active ? "Stop Stream" : "Start Replay Stream"}
          </button>
          <button
            className="btn btn-primary btn-sm"
            disabled={busyAction}
            onClick={() => onReplay(25)}
          >
            <Database size={13} />
            Ingest +25 Flows
          </button>
          <button className="btn btn-sm" onClick={loadFlows}>
            <RefreshCw size={13} />
            Refresh
          </button>
        </div>
      </div>

      <ErrorBanner error={error} onRetry={loadFlows} />

      <div className="card">
        <div className="toolbar">
          <div className="control-group">
            <div style={{ position: "relative", display: "flex", alignItems: "center" }}>
              <Search size={14} style={{ position: "absolute", left: 9, color: "var(--text-muted)" }} />
              <input
                className="input"
                style={{ paddingLeft: 28, width: 230 }}
                placeholder="Search IP, port, or flow ID..."
                value={search}
                onChange={(e) => {
                  setOffset(0);
                  setSearch(e.target.value);
                }}
              />
            </div>

            <select
              className="select"
              value={classFilter}
              onChange={(e) => {
                setOffset(0);
                setClassFilter(e.target.value);
              }}
            >
              {CLASSES.map((c) => (
                <option key={c} value={c}>
                  Class: {c}
                </option>
              ))}
            </select>

            <select
              className="select"
              value={protoFilter}
              onChange={(e) => {
                setOffset(0);
                setProtoFilter(e.target.value);
              }}
            >
              {PROTOCOLS.map((p) => (
                <option key={p} value={p}>
                  Protocol: {p}
                </option>
              ))}
            </select>
          </div>

          <div className="control-group" style={{ fontSize: 12, color: "var(--text-secondary)" }}>
            <span className="mono">
              Showing {total === 0 ? 0 : offset + 1}–{Math.min(offset + PAGE_SIZE, total)} of {total}
            </span>
            <button
              className="btn btn-sm"
              disabled={offset === 0}
              onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
            >
              <ChevronLeft size={14} />
            </button>
            <button
              className="btn btn-sm"
              disabled={offset + PAGE_SIZE >= total}
              onClick={() => setOffset(offset + PAGE_SIZE)}
            >
              <ChevronRight size={14} />
            </button>
          </div>
        </div>

        {loading ? (
          <LoadingState />
        ) : flows.length === 0 ? (
          <EmptyState
            title="No network flows match current filters"
            description="Start the dataset replay stream or click 'Ingest +25 Flows' to inspect live flow predictions."
          />
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Timestamp</th>
                  <th>Flow ID</th>
                  <th>Src IP : Port</th>
                  <th>Dst IP : Port</th>
                  <th>Proto</th>
                  <th>Duration (µs)</th>
                  <th>Packets</th>
                  <th>Bytes</th>
                  <th>Predicted Class</th>
                  <th>Conf</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {flows.map((f) => (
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
                    <td className="mono">{f.flow_duration}</td>
                    <td className="mono">{f.total_packets}</td>
                    <td className="mono">{formatBytes(f.total_bytes)}</td>
                    <td>
                      <ClassBadge predictedClass={f.predicted_class} />
                    </td>
                    <td className="mono">{(f.confidence * 100).toFixed(1)}%</td>
                    <td>
                      <button
                        className="btn btn-sm"
                        onClick={() => onExplainFlow(f.flow_id)}
                      >
                        SHAP
                      </button>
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
