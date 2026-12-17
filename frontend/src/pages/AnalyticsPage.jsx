import React, { useCallback, useEffect, useState } from "react";
import { Database, RefreshCw } from "lucide-react";
import { nidsApi } from "../api/client";
import { EmptyState, ErrorBanner, LoadingState } from "../components/Badges";
import { ClassDistributionChart, SimpleBarChart, TrafficTimelineChart } from "../components/Charts";

export function AnalyticsPage({ onReplay, busyAction, lastWsEventAt }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const loadAnalytics = useCallback(async () => {
    try {
      setError(null);
      const res = await nidsApi.getAnalytics();
      setData(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAnalytics();
  }, [loadAnalytics, lastWsEventAt]);

  if (loading && !data) return <LoadingState />;

  return (
    <>
      <div className="toolbar">
        <div style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>
          Aggregated from <span className="mono">{data?.total_flows ?? 0}</span> buffered flows processed by the ML backend.
        </div>
        <div className="control-group">
          <button className="btn btn-primary btn-sm" disabled={busyAction} onClick={() => onReplay(25)}>
            <Database size={13} />
            Replay 25 Flows
          </button>
          <button className="btn btn-sm" onClick={loadAnalytics}>
            <RefreshCw size={13} />
            Refresh
          </button>
        </div>
      </div>

      <ErrorBanner error={error} onRetry={loadAnalytics} />

      {!data?.has_data ? (
        <EmptyState
          title="No analytics data available yet"
          description="Charts are strictly derived from real processed backend flows. Replay synthetic flows or send traffic to POST /predict to populate analytics."
          action={
            <button className="btn btn-primary btn-sm" disabled={busyAction} onClick={() => onReplay(25)}>
              Replay 25 Synthetic Flows
            </button>
          }
        />
      ) : (
        <>
          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Normal vs Malicious Traffic</h2>
                  <div className="card-subtitle">Overall binary split across buffered flows</div>
                </div>
              </div>
              <ClassDistributionChart distribution={data.normal_vs_malicious} />
            </div>

            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Attack Category Distribution</h2>
                  <div className="card-subtitle">Frequency of malicious attack classes</div>
                </div>
              </div>
              <SimpleBarChart
                labels={Object.keys(data.attack_categories)}
                values={Object.values(data.attack_categories)}
                label="Detections"
                color="#D96868"
              />
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Traffic Trends Over Time</h2>
                  <div className="card-subtitle">Normal vs malicious flow volume by timestamp bucket</div>
                </div>
              </div>
              <TrafficTimelineChart timeline={data.timeline} />
            </div>

            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Protocol Distribution</h2>
                  <div className="card-subtitle">Transport layer breakdown of processed flows</div>
                </div>
              </div>
              <SimpleBarChart
                labels={Object.keys(data.protocol_distribution)}
                values={Object.values(data.protocol_distribution)}
                label="Flows"
                color="#78B88A"
              />
            </div>
          </div>
        </>
      )}
    </>
  );
}
