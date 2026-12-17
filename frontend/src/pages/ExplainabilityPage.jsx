import React, { useCallback, useEffect, useState } from "react";
import { AlertTriangle, RefreshCw, Sparkles } from "lucide-react";
import { formatTimestamp, nidsApi } from "../api/client";
import { ClassBadge, EmptyState, ErrorBanner, LoadingState } from "../components/Badges";
import { ShapDivergingBars } from "../components/Charts";

export function ExplainabilityPage({ selectedFlowId, onSelectFlow, onReplay, busyAction }) {
  const [flows, setFlows] = useState([]);
  const [explainData, setExplainData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const loadFlowList = useCallback(async () => {
    try {
      const res = await nidsApi.getFlows({ limit: 50, offset: 0 });
      const items = res.items || [];
      setFlows(items);
      if (!selectedFlowId && items.length > 0) {
        onSelectFlow(items[0].flow_id);
      }
    } catch (err) {
      setError(err.message);
    }
  }, [selectedFlowId, onSelectFlow]);

  const fetchExplanation = useCallback(async (flowId, overrideModel = null) => {
    if (!flowId) return;
    try {
      setLoading(true);
      setError(null);
      const res = await nidsApi.explainFlow(flowId, overrideModel);
      setExplainData(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadFlowList();
  }, [loadFlowList]);

  useEffect(() => {
    if (selectedFlowId) {
      fetchExplanation(selectedFlowId);
    }
  }, [selectedFlowId, fetchExplanation]);

  const flow = explainData?.flow;
  const shap = explainData?.shap;

  return (
    <>
      <div className="toolbar card" style={{ flexDirection: "row" }}>
        <div className="control-group" style={{ flex: 1 }}>
          <label style={{ fontSize: 12, color: "var(--text-secondary)" }}>Selected Flow:</label>
          <select
            className="select mono"
            style={{ minWidth: 300, maxWidth: "100%" }}
            value={selectedFlowId || ""}
            onChange={(e) => onSelectFlow(e.target.value)}
          >
            {flows.length === 0 ? (
              <option value="">No flows processed yet</option>
            ) : (
              flows.map((f) => (
                <option key={f.flow_id} value={f.flow_id}>
                  {f.flow_id.slice(0, 8)} | {f.src_ip}:{f.src_port} → {f.dst_ip}:{f.dst_port} | {f.predicted_class} ({(f.confidence * 100).toFixed(1)}%)
                </option>
              ))
            )}
          </select>
        </div>

        <div className="control-group">
          <button className="btn btn-sm" onClick={loadFlowList}>
            <RefreshCw size={13} />
            Refresh Flows
          </button>
          {selectedFlowId ? (
            <button className="btn btn-primary btn-sm" onClick={() => fetchExplanation(selectedFlowId, "lightgbm-v1.0")}>
              <Sparkles size={13} />
              Explain with LightGBM TreeSHAP
            </button>
          ) : null}
        </div>
      </div>

      <ErrorBanner error={error} />

      {flows.length === 0 ? (
        <EmptyState
          title="No flows available to explain"
          description="Process or replay flows first, then select any flow to inspect its exact TreeSHAP feature attributions."
          action={
            <button className="btn btn-primary btn-sm" disabled={busyAction} onClick={() => onReplay(25)}>
              Replay 25 Synthetic Flows
            </button>
          }
        />
      ) : loading ? (
        <LoadingState message="Computing genuine SHAP feature attributions..." />
      ) : explainData ? (
        <>
          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-top"><span>Predicted Class</span></div>
              <div style={{ marginTop: 4 }}><ClassBadge predictedClass={flow?.predicted_class} /></div>
              <div className="kpi-meta mono">Confidence: {((flow?.confidence || 0) * 100).toFixed(2)}%</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-top"><span>5-Tuple Endpoint</span></div>
              <div className="mono" style={{ fontSize: 13, fontWeight: 600 }}>
                {flow?.src_ip}:{flow?.src_port} → {flow?.dst_ip}:{flow?.dst_port}
              </div>
              <div className="kpi-meta mono">{flow?.protocol_name} | {formatTimestamp(flow?.inference_timestamp)}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-top"><span>SHAP Engine</span></div>
              <div className="mono" style={{ fontSize: 13.5, fontWeight: 600 }}>
                {shap?.available ? shap.explainer_type : "Unavailable"}
              </div>
              <div className="kpi-meta mono">Model: {shap?.model_name || flow?.model_name}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-top"><span>Base Value / Latency</span></div>
              <div className="mono" style={{ fontSize: 18, fontWeight: 700 }}>
                {shap?.available ? shap.base_value : "—"}
              </div>
              <div className="kpi-meta mono">
                {shap?.available ? `${shap.explanation_latency_ms} ms` : "No fabricated values shown"}
              </div>
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">
                  <Sparkles size={16} color="var(--accent)" />
                  Top Contributing Network Traffic Features (SHAP)
                </h2>
                <div className="card-subtitle">
                  Exact feature attributions showing positive (increases predicted-class score) vs negative (decreases score) contributions.
                </div>
              </div>
            </div>

            {shap?.available ? (
              <ShapDivergingBars contributions={shap.contributions} />
            ) : (
              <div className="notice-banner warn">
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <AlertTriangle size={16} />
                  <span>{shap?.reason || "SHAP explanation unavailable for the active model."}</span>
                </div>
                <button
                  className="btn btn-primary btn-sm"
                  onClick={() => fetchExplanation(selectedFlowId, "lightgbm-v1.0")}
                >
                  Compute with LightGBM TreeSHAP
                </button>
              </div>
            )}
          </div>
        </>
      ) : null}
    </>
  );
}
