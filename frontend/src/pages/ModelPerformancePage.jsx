import React, { useCallback, useEffect, useState } from "react";
import { CheckCircle2, Cpu, RefreshCw } from "lucide-react";
import { nidsApi } from "../api/client";
import { EmptyState, ErrorBanner, LoadingState } from "../components/Badges";
import { ModelComparisonChart } from "../components/Charts";

export function ModelPerformancePage({ onModelSwitched }) {
  const [evalData, setEvalData] = useState(null);
  const [selectedModel, setSelectedModel] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [switching, setSwitching] = useState(false);

  const loadEval = useCallback(async (refresh = false) => {
    try {
      setLoading(true);
      setError(null);
      const res = await nidsApi.getModelEvaluation(refresh);
      setEvalData(res);
      if (res.models?.length) {
        const active = res.models.find((m) => m.is_active) || res.models[0];
        setSelectedModel((prev) => prev || active.name);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadEval(false);
  }, [loadEval]);

  const handleActivate = async (modelName) => {
    try {
      setSwitching(true);
      await nidsApi.setActiveModel(modelName);
      await loadEval(false);
      await onModelSwitched?.();
    } catch (err) {
      setError(err.message);
    } finally {
      setSwitching(false);
    }
  };

  if (loading && !evalData) {
    return <LoadingState message="Evaluating LightGBM and PyTorch MLP against data/processed/test.parquet..." />;
  }

  const models = evalData?.models || [];
  const dataset = evalData?.dataset || {};
  const inspected = models.find((m) => m.name === selectedModel) || models[0];
  const classes = dataset.classes || [];

  return (
    <>
      <div className="notice-banner warn">
        <div>
          <strong>Evaluation Dataset:</strong>{" "}
          <span className="mono">{dataset.path || "data/processed/test.parquet"}</span> (
          <span className="mono">{dataset.num_samples || 0}</span> flows,{" "}
          {dataset.is_synthetic ? "synthetic CICIDS2017 split" : "real CICIDS2017 DDoS test split"}).{" "}
          {dataset.note}
        </div>
        <button className="btn btn-sm" disabled={loading} onClick={() => loadEval(true)}>
          <RefreshCw size={13} />
          Re-run Evaluation
        </button>
      </div>

      <ErrorBanner error={error} onRetry={() => loadEval(false)} />

      {!evalData?.available ? (
        <EmptyState
          title="Model evaluation unavailable"
          description={evalData?.reason || "Evaluation dataset could not be loaded."}
        />
      ) : (
        <>
          <div className="grid-2">
            {models.map((m) => (
              <div className="card" key={m.name}>
                <div className="card-header">
                  <div>
                    <h2 className="card-title">
                      <Cpu size={16} color="var(--accent)" />
                      {m.name}
                    </h2>
                    <div className="card-subtitle">{m.class}</div>
                  </div>
                  <div className="control-group">
                    {m.is_active ? (
                      <span className="badge badge-normal">
                        <CheckCircle2 size={12} /> Active
                      </span>
                    ) : (
                      <button
                        className="btn btn-primary btn-sm"
                        disabled={switching}
                        onClick={() => handleActivate(m.name)}
                      >
                        Set Active
                      </button>
                    )}
                  </div>
                </div>

                <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 10 }}>
                  <div>
                    <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Accuracy</div>
                    <div className="mono" style={{ fontSize: 18, fontWeight: 700 }}>
                      {(m.metrics.accuracy * 100).toFixed(2)}%
                    </div>
                  </div>
                  <div>
                    <div style={{ fontSize: 11, color: "var(--text-muted)" }}>F1 (Macro)</div>
                    <div className="mono" style={{ fontSize: 18, fontWeight: 700 }}>
                      {m.metrics.f1_macro.toFixed(4)}
                    </div>
                  </div>
                  <div>
                    <div style={{ fontSize: 11, color: "var(--text-muted)" }}>ROC-AUC (OvR)</div>
                    <div className="mono" style={{ fontSize: 18, fontWeight: 700 }}>
                      {m.metrics.roc_auc_ovr_macro !== null ? m.metrics.roc_auc_ovr_macro.toFixed(4) : "N/A"}
                    </div>
                  </div>
                  <div>
                    <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Precision (Macro)</div>
                    <div className="mono">{m.metrics.precision_macro.toFixed(4)}</div>
                  </div>
                  <div>
                    <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Recall (Macro)</div>
                    <div className="mono">{m.metrics.recall_macro.toFixed(4)}</div>
                  </div>
                  <div>
                    <div style={{ fontSize: 11, color: "var(--text-muted)" }}>Avg Latency</div>
                    <div className="mono">{m.avg_ms_per_flow} ms/flow</div>
                  </div>
                </div>
              </div>
            ))}
          </div>

          <div className="card">
            <div className="card-header">
              <div>
                <h2 className="card-title">Model Comparison (LightGBM vs PyTorch MLP)</h2>
                <div className="card-subtitle">Computed on all {dataset.num_samples} test flows</div>
              </div>
            </div>
            <ModelComparisonChart models={models} />
          </div>

          {inspected ? (
            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Confusion Matrix & Per-Class Metrics</h2>
                  <div className="card-subtitle">Rows = Ground Truth Label, Columns = Predicted Class</div>
                </div>
                <select
                  className="select mono"
                  value={inspected.name}
                  onChange={(e) => setSelectedModel(e.target.value)}
                >
                  {models.map((m) => (
                    <option key={m.name} value={m.name}>
                      {m.name}
                    </option>
                  ))}
                </select>
              </div>

              <div className="grid-2">
                <div className="table-wrap">
                  <table className="cm-table">
                    <thead>
                      <tr>
                        <th>True \ Pred</th>
                        {classes.map((c) => (
                          <th key={c}>{c}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {inspected.confusion_matrix.map((row, rIdx) => {
                        const rowMax = Math.max(...row, 1);
                        return (
                          <tr key={classes[rIdx]}>
                            <th style={{ textAlign: "left" }}>{classes[rIdx]}</th>
                            {row.map((val, cIdx) => {
                              const alpha = val > 0 ? Math.max(0.12, val / rowMax * 0.45) : 0;
                              return (
                                <td
                                  key={cIdx}
                                  className="mono"
                                  style={{
                                    background:
                                      val > 0
                                        ? rIdx === cIdx
                                          ? `rgba(120, 184, 138, ${alpha})`
                                          : `rgba(217, 104, 104, ${alpha})`
                                        : "transparent",
                                  }}
                                >
                                  {val}
                                </td>
                              );
                            })}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Class</th>
                        <th>Precision</th>
                        <th>Recall</th>
                        <th>F1</th>
                        <th>Support</th>
                        <th>Predicted</th>
                      </tr>
                    </thead>
                    <tbody>
                      {inspected.per_class.map((row) => (
                        <tr key={row.class_name}>
                          <td>{row.class_name}</td>
                          <td className="mono">{row.precision.toFixed(4)}</td>
                          <td className="mono">{row.recall.toFixed(4)}</td>
                          <td className="mono">{row.f1_score.toFixed(4)}</td>
                          <td className="mono">{row.support}</td>
                          <td className="mono">{row.predicted_count}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          ) : null}
        </>
      )}
    </>
  );
}
