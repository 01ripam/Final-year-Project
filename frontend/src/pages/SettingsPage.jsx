import React, { useEffect, useState } from "react";
import { Cpu, Play, RefreshCw, Settings as SettingsIcon, Square, Trash2 } from "lucide-react";
import { nidsApi } from "../api/client";
import { ErrorBanner } from "../components/Badges";

export function SettingsPage({
  activeModel,
  pollMs,
  onChangePollMs,
  monitoring,
  onToggleMonitor,
  onReplay,
  onClear,
  onModelSwitched,
}) {
  const [models, setModels] = useState([]);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState(null);
  const [message, setMessage] = useState(null);

  useEffect(() => {
    nidsApi
      .getModels()
      .then((res) => setModels(res.models || []))
      .catch((err) => setError(err.message));
  }, [activeModel]);

  const handleModelChange = async (name) => {
    try {
      setSaving(true);
      setError(null);
      setMessage(null);
      await nidsApi.setActiveModel(name);
      await onModelSwitched?.();
      setMessage(`Active inference model switched to ${name}.`);
    } catch (err) {
      setError(err.message);
    } finally {
      setSaving(false);
    }
  };

  return (
    <>
      <ErrorBanner error={error} />
      {message ? (
        <div className="notice-banner info">
          <span>{message}</span>
        </div>
      ) : null}

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">
                <Cpu size={16} color="var(--accent)" />
                Active ML Model Selection
              </h2>
              <div className="card-subtitle">
                Switches <span className="mono">registry.active</span> in the FastAPI inference service without restarting.
              </div>
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {models.map((m) => (
              <label
                key={m.name}
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  padding: "10px 12px",
                  borderRadius: 8,
                  border: `1px solid ${m.is_active ? "var(--accent-border)" : "var(--border-subtle)"}`,
                  background: m.is_active ? "var(--accent-dim)" : "var(--bg-canvas)",
                  cursor: "pointer",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                  <input
                    type="radio"
                    name="active_model"
                    checked={m.is_active}
                    disabled={saving}
                    onChange={() => handleModelChange(m.name)}
                  />
                  <div>
                    <div className="mono" style={{ fontWeight: 600 }}>{m.name}</div>
                    <div style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                      {m.class} · {m.num_features} features · {m.num_classes} classes
                    </div>
                  </div>
                </div>
                {m.is_active ? <span className="badge badge-normal">Active</span> : null}
              </label>
            ))}
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">
                <SettingsIcon size={16} color="var(--accent)" />
                Telemetry Polling & Dataset Replay Controls
              </h2>
              <div className="card-subtitle">
                Configure dashboard refresh cadence and synthetic CICIDS2017 stream replay.
              </div>
            </div>
          </div>

          <label style={{ fontSize: 12.5, color: "var(--text-secondary)", display: "flex", flexDirection: "column", gap: 6 }}>
            Background Polling Fallback Interval
            <select
              className="select"
              value={pollMs}
              onChange={(e) => onChangePollMs(Number(e.target.value))}
            >
              <option value={3000}>Every 3 seconds</option>
              <option value={5000}>Every 5 seconds (Default)</option>
              <option value={10000}>Every 10 seconds</option>
              <option value={0}>Manual refresh + WebSocket only</option>
            </select>
          </label>

          <div className="control-group" style={{ marginTop: 8 }}>
            <button
              className={`btn btn-sm ${monitoring?.active ? "btn-danger" : "btn-success"}`}
              onClick={onToggleMonitor}
            >
              {monitoring?.active ? <Square size={13} /> : <Play size={13} />}
              {monitoring?.active ? "Stop Replay Stream" : "Start Replay Stream"}
            </button>
            <button className="btn btn-primary btn-sm" onClick={() => onReplay(50)}>
              <RefreshCw size={13} />
              Replay 50 Flows
            </button>
            <button className="btn btn-sm" onClick={onClear}>
              <Trash2 size={13} />
              Clear Buffer
            </button>
          </div>
        </div>
      </div>
    </>
  );
}
