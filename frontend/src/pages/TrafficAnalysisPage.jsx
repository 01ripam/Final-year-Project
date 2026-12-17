import React, { useCallback, useEffect, useState } from "react";
import { Network, RefreshCw } from "lucide-react";
import { formatBytes, formatNumber, nidsApi } from "../api/client";
import { EmptyState, ErrorBanner, LoadingState } from "../components/Badges";
import { SimpleBarChart } from "../components/Charts";

export function TrafficAnalysisPage({ onReplay, busyAction, lastWsEventAt }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const load = useCallback(async () => {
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
    load();
  }, [load, lastWsEventAt]);

  if (loading && !data) return <LoadingState />;

  const vol = data?.traffic_volume || {};

  return (
    <>
      <div className="toolbar">
        <div style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>
          Packet, byte, IP, and destination port telemetry computed from processed flows.
        </div>
        <button className="btn btn-sm" onClick={load}>
          <RefreshCw size={13} />
          Refresh
        </button>
      </div>

      <ErrorBanner error={error} onRetry={load} />

      {!data?.has_data ? (
        <EmptyState
          title="No traffic telemetry available"
          description="Process network flows via dataset replay or POST /predict to analyze top talkers, destination ports, and packet rates."
          action={
            <button className="btn btn-primary btn-sm" disabled={busyAction} onClick={() => onReplay(25)}>
              Replay 25 Synthetic Flows
            </button>
          }
        />
      ) : (
        <>
          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-top">
                <span>Total Packets</span>
                <Network size={15} color="var(--accent)" />
              </div>
              <div className="kpi-value">{formatNumber(vol.total_packets)}</div>
              <div className="kpi-meta">Forward + backward packets</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-top">
                <span>Total Payload Bytes</span>
              </div>
              <div className="kpi-value">{formatBytes(vol.total_bytes)}</div>
              <div className="kpi-meta">Across {data.total_flows} flows</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-top">
                <span>Avg Flow Duration</span>
              </div>
              <div className="kpi-value">{formatNumber(vol.avg_flow_duration_us)} µs</div>
              <div className="kpi-meta">Microsecond flow span</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-top">
                <span>Avg Throughput</span>
              </div>
              <div className="kpi-value">{formatBytes(vol.avg_bytes_per_sec)}/s</div>
              <div className="kpi-meta">Mean flow byte rate</div>
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Top Source IPs</h2>
                  <div className="card-subtitle">Most active flow origins in current buffer</div>
                </div>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Source IP</th>
                      <th>Flows</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(data.top_src_ips || []).map((row) => (
                      <tr key={row.ip}>
                        <td className="mono">{row.ip}</td>
                        <td className="mono">{row.count}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Top Destination Ports</h2>
                  <div className="card-subtitle">Targeted service ports across processed flows</div>
                </div>
              </div>
              <SimpleBarChart
                labels={(data.top_dst_ports || []).map((p) => `Port ${p.port}`)}
                values={(data.top_dst_ports || []).map((p) => p.count)}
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
