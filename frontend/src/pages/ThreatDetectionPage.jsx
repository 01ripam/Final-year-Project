import React, { useCallback, useEffect, useState } from "react";
import { Play, RefreshCw, ShieldAlert, Sparkles } from "lucide-react";
import { formatTimestamp, nidsApi } from "../api/client";
import { ClassBadge, EmptyState, ErrorBanner, SeverityBadge } from "../components/Badges";

const ATTACK_CLASSES = ["Normal", "DoS", "DDoS", "Port Scan", "Brute Force", "Botnet", "Web Attack"];

export function ThreatDetectionPage({ overview, onExplainFlow, onDataChanged }) {
  const [sampleLabel, setSampleLabel] = useState("ALL");
  const [sampleVector, setSampleVector] = useState(null);
  const [sampleGt, setSampleGt] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [predicting, setPredicting] = useState(false);
  const [error, setError] = useState(null);
  const [flows, setFlows] = useState([]);

  const loadSample = useCallback(async (lbl = sampleLabel) => {
    try {
      setError(null);
      const res = await nidsApi.getSampleFlow(lbl);
      setSampleVector(res.vector);
      setSampleGt(res.ground_truth_label);
      setPrediction(null);
    } catch (err) {
      setError(err.message);
    }
  }, [sampleLabel]);

  const loadFlows = useCallback(async () => {
    try {
      const res = await nidsApi.getFlows({ limit: 25, offset: 0 });
      setFlows(res.items || []);
    } catch {
      // handled at parent
    }
  }, []);

  useEffect(() => {
    loadSample("ALL");
    loadFlows();
  }, [loadFlows]);

  const runPredict = async () => {
    if (!sampleVector) return;
    try {
      setPredicting(true);
      setError(null);
      const res = await nidsApi.predictFlow(sampleVector);
      setPrediction(res);
      await loadFlows();
      await onDataChanged?.();
    } catch (err) {
      setError(err.message);
    } finally {
      setPredicting(false);
    }
  };

  const updateField = (field, val, isInt = false) => {
    setSampleVector((prev) => ({
      ...prev,
      [field]: isInt ? parseInt(val || "0", 10) : parseFloat(val || "0"),
    }));
  };

  const classDist = overview?.class_distribution || {};

  return (
    <>
      <ErrorBanner error={error} />

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">
              <ShieldAlert size={16} color="var(--accent)" />
              7-Class Intrusion Taxonomy Coverage
            </h2>
            <div className="card-subtitle">
              Documented severity rule: {overview?.severity_rule || "Deterministic confidence & attack-class mapping"}
            </div>
          </div>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(135px, 1fr))", gap: 10 }}>
          {ATTACK_CLASSES.map((cls) => (
            <div
              key={cls}
              style={{
                padding: "10px 12px",
                borderRadius: 8,
                border: "1px solid var(--border-subtle)",
                background: "var(--bg-canvas)",
              }}
            >
              <div style={{ marginBottom: 6 }}>
                <ClassBadge predictedClass={cls} />
              </div>
              <div className="mono" style={{ fontSize: 20, fontWeight: 700 }}>
                {classDist[cls] ?? 0}
              </div>
              <div style={{ fontSize: 11, color: "var(--text-muted)" }}>detected flows</div>
            </div>
          ))}
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Live Flow Inference Tester (POST /predict)</h2>
              <div className="card-subtitle">
                Load a sample flow from <span className="mono">test.parquet</span> (synthetic), edit key features, and classify live.
              </div>
            </div>
          </div>

          <div className="toolbar">
            <div className="control-group">
              <select
                className="select"
                value={sampleLabel}
                onChange={(e) => {
                  setSampleLabel(e.target.value);
                  loadSample(e.target.value);
                }}
              >
                <option value="ALL">Sample Label: Any</option>
                {ATTACK_CLASSES.map((c) => (
                  <option key={c} value={c}>
                    Dataset Label: {c}
                  </option>
                ))}
              </select>
              <button className="btn btn-sm" onClick={() => loadSample(sampleLabel)}>
                <RefreshCw size={13} />
                Load Another Sample
              </button>
            </div>
            {sampleGt ? (
              <span className="badge badge-muted">Dataset Ground Truth: {sampleGt}</span>
            ) : null}
          </div>

          {sampleVector ? (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: 10 }}>
              <label style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
                Source IP
                <input
                  className="input mono"
                  style={{ width: "100%", marginTop: 4 }}
                  value={sampleVector.src_ip}
                  onChange={(e) => setSampleVector({ ...sampleVector, src_ip: e.target.value })}
                />
              </label>
              <label style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
                Destination IP
                <input
                  className="input mono"
                  style={{ width: "100%", marginTop: 4 }}
                  value={sampleVector.dst_ip}
                  onChange={(e) => setSampleVector({ ...sampleVector, dst_ip: e.target.value })}
                />
              </label>
              <label style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
                Destination Port
                <input
                  type="number"
                  className="input mono"
                  style={{ width: "100%", marginTop: 4 }}
                  value={sampleVector.dst_port}
                  onChange={(e) => updateField("dst_port", e.target.value, true)}
                />
              </label>
              <label style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
                Flow Duration (µs)
                <input
                  type="number"
                  className="input mono"
                  style={{ width: "100%", marginTop: 4 }}
                  value={sampleVector.flow_duration}
                  onChange={(e) => updateField("flow_duration", e.target.value)}
                />
              </label>
              <label style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
                Fwd Packets
                <input
                  type="number"
                  className="input mono"
                  style={{ width: "100%", marginTop: 4 }}
                  value={sampleVector.total_fwd_packets}
                  onChange={(e) => updateField("total_fwd_packets", e.target.value, true)}
                />
              </label>
              <label style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
                Flow Bytes / sec
                <input
                  type="number"
                  className="input mono"
                  style={{ width: "100%", marginTop: 4 }}
                  value={sampleVector.flow_bytes_per_sec}
                  onChange={(e) => updateField("flow_bytes_per_sec", e.target.value)}
                />
              </label>
            </div>
          ) : null}

          <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
            <button
              className="btn btn-primary"
              disabled={!sampleVector || predicting}
              onClick={runPredict}
            >
              <Play size={14} />
              {predicting ? "Running ML Inference..." : "Run Live Classification"}
            </button>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Classification Output</h2>
              <div className="card-subtitle">Real-time softmax / tree probabilities from active model</div>
            </div>
            {prediction ? (
              <button className="btn btn-sm" onClick={() => onExplainFlow(prediction.flow_id)}>
                <Sparkles size={13} />
                Explain with SHAP
              </button>
            ) : null}
          </div>

          {prediction ? (
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
                <div>
                  <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Predicted Class</div>
                  <div style={{ marginTop: 4 }}>
                    <ClassBadge predictedClass={prediction.predicted_class} />
                  </div>
                </div>
                <div>
                  <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Confidence</div>
                  <div className="mono" style={{ fontSize: 18, fontWeight: 700 }}>
                    {(prediction.confidence * 100).toFixed(2)}%
                  </div>
                </div>
                <div>
                  <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Model / Latency</div>
                  <div className="mono" style={{ fontSize: 12.5 }}>
                    {prediction.model_name} ({prediction.inference_latency_ms.toFixed(2)} ms)
                  </div>
                </div>
              </div>

              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                {Object.entries(prediction.class_probabilities || {})
                  .sort((a, b) => b[1] - a[1])
                  .map(([cls, prob]) => (
                    <div key={cls} style={{ display: "grid", gridTemplateColumns: "100px 1fr 62px", alignItems: "center", gap: 8, fontSize: 12 }}>
                      <span>{cls}</span>
                      <div style={{ height: 8, background: "var(--bg-canvas)", borderRadius: 4, overflow: "hidden" }}>
                        <div
                          style={{
                            width: `${(prob * 100).toFixed(2)}%`,
                            height: "100%",
                            background: cls === "Normal" ? "var(--normal)" : "var(--accent)",
                          }}
                        />
                      </div>
                      <span className="mono" style={{ textAlign: "right" }}>
                        {(prob * 100).toFixed(2)}%
                      </span>
                    </div>
                  ))}
              </div>
            </div>
          ) : (
            <EmptyState
              title="Ready to classify a network flow"
              description="Click 'Run Live Classification' to invoke POST /predict and inspect the active model's 7-class probability distribution."
            />
          )}
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Recent Classification Log</h2>
            <div className="card-subtitle">Normal vs malicious predictions with confidence and severity</div>
          </div>
        </div>
        {flows.length > 0 ? (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Flow</th>
                  <th>Model</th>
                  <th>Classification</th>
                  <th>Severity</th>
                  <th>Confidence</th>
                  <th>Latency</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {flows.map((f) => (
                  <tr key={f.flow_id}>
                    <td className="mono">{formatTimestamp(f.inference_timestamp)}</td>
                    <td className="mono">
                      {f.src_ip}:{f.src_port} → {f.dst_ip}:{f.dst_port} ({f.protocol_name})
                    </td>
                    <td className="mono">{f.model_name}</td>
                    <td>
                      <ClassBadge predictedClass={f.predicted_class} />
                    </td>
                    <td>
                      <SeverityBadge severity={f.severity} />
                    </td>
                    <td className="mono">{(f.confidence * 100).toFixed(2)}%</td>
                    <td className="mono">{f.inference_latency_ms} ms</td>
                    <td>
                      <button className="btn btn-sm" onClick={() => onExplainFlow(f.flow_id)}>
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
            title="No threat detections recorded yet"
            description="Submit a flow above or replay flows from the Overview page."
          />
        )}
      </div>
    </>
  );
}
