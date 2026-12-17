import React, { useCallback, useEffect, useRef, useState } from "react";
import { createAlertWebSocket, nidsApi } from "./api/client";
import { ErrorBanner } from "./components/Badges";
import { Layout } from "./components/Layout";
import { AlertsPage } from "./pages/AlertsPage";
import { AnalyticsPage } from "./pages/AnalyticsPage";
import { ExplainabilityPage } from "./pages/ExplainabilityPage";
import { LiveMonitoringPage } from "./pages/LiveMonitoringPage";
import { ModelPerformancePage } from "./pages/ModelPerformancePage";
import { OverviewPage } from "./pages/OverviewPage";
import { SettingsPage } from "./pages/SettingsPage";
import { SystemHealthPage } from "./pages/SystemHealthPage";
import { ThreatDetectionPage } from "./pages/ThreatDetectionPage";
import { TrafficAnalysisPage } from "./pages/TrafficAnalysisPage";

export default function App() {
  const [activePage, setActivePage] = useState("overview");
  const [overview, setOverview] = useState(null);
  const [backendStatus, setBackendStatus] = useState("connecting");
  const [wsStatus, setWsStatus] = useState("connecting");
  const [loading, setLoading] = useState(true);
  const [busyAction, setBusyAction] = useState(false);
  const [error, setError] = useState(null);
  const [selectedFlowId, setSelectedFlowId] = useState(null);
  const [pollMs, setPollMs] = useState(5000);
  const [lastWsEventAt, setLastWsEventAt] = useState(0);

  const inFlightRef = useRef(false);

  const refreshOverview = useCallback(async () => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    try {
      const data = await nidsApi.getOverview();
      setOverview(data);
      setBackendStatus("connected");
      setError(null);
    } catch (err) {
      setBackendStatus("disconnected");
      setError(err.message || "Unable to reach FastAPI backend");
    } finally {
      inFlightRef.current = false;
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    refreshOverview();
  }, [refreshOverview]);

  useEffect(() => {
    if (!pollMs || pollMs <= 0) return undefined;
    const timer = setInterval(() => {
      refreshOverview();
    }, pollMs);
    return () => clearInterval(timer);
  }, [pollMs, refreshOverview]);

  useEffect(() => {
    let ws;
    let reconnectTimer;
    let disposed = false;

    const connect = () => {
      if (disposed) return;
      ws = createAlertWebSocket({
        onStatusChange: (status) => {
          if (!disposed) setWsStatus(status);
          if (!disposed && status === "disconnected") {
            reconnectTimer = setTimeout(connect, 3000);
          }
        },
        onMessage: (payload) => {
          if (!disposed && payload?.type === "flow_event") {
            setLastWsEventAt(Date.now());
            refreshOverview();
          }
        },
      });
    };

    connect();

    return () => {
      disposed = true;
      clearTimeout(reconnectTimer);
      if (ws && ws.readyState <= WebSocket.OPEN) {
        ws.close();
      }
    };
  }, [refreshOverview]);

  const handleReplay = async (count = 25) => {
    try {
      setBusyAction(true);
      setError(null);
      await nidsApi.replayDataset(count, "ALL");
      await refreshOverview();
      setLastWsEventAt(Date.now());
    } catch (err) {
      setError(err.message);
    } finally {
      setBusyAction(false);
    }
  };

  const handleToggleMonitor = async () => {
    try {
      setBusyAction(true);
      setError(null);
      if (overview?.monitoring?.active) {
        await nidsApi.stopMonitor();
      } else {
        await nidsApi.startMonitor(1.2, 2);
      }
      await refreshOverview();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusyAction(false);
    }
  };

  const handleClear = async () => {
    try {
      setBusyAction(true);
      setError(null);
      await nidsApi.clearFlows();
      setSelectedFlowId(null);
      await refreshOverview();
      setLastWsEventAt(Date.now());
    } catch (err) {
      setError(err.message);
    } finally {
      setBusyAction(false);
    }
  };

  const handleExplainFlow = (flowId) => {
    setSelectedFlowId(flowId);
    setActivePage("shap");
  };

  const renderPage = () => {
    switch (activePage) {
      case "overview":
        return (
          <OverviewPage
            overview={overview}
            loading={loading}
            busyAction={busyAction}
            onReplay={handleReplay}
            onToggleMonitor={handleToggleMonitor}
            onClear={handleClear}
            onRefresh={refreshOverview}
            onExplainFlow={handleExplainFlow}
            onNavigate={setActivePage}
          />
        );
      case "live":
        return (
          <LiveMonitoringPage
            monitoring={overview?.monitoring}
            wsStatus={wsStatus}
            busyAction={busyAction}
            onToggleMonitor={handleToggleMonitor}
            onReplay={handleReplay}
            onExplainFlow={handleExplainFlow}
            lastWsEventAt={lastWsEventAt}
          />
        );
      case "threats":
        return (
          <ThreatDetectionPage
            overview={overview}
            onExplainFlow={handleExplainFlow}
            onDataChanged={refreshOverview}
          />
        );
      case "alerts":
        return (
          <AlertsPage
            onExplainFlow={handleExplainFlow}
            onDataChanged={refreshOverview}
            lastWsEventAt={lastWsEventAt}
          />
        );
      case "analytics":
        return (
          <AnalyticsPage
            onReplay={handleReplay}
            busyAction={busyAction}
            lastWsEventAt={lastWsEventAt}
          />
        );
      case "traffic":
        return (
          <TrafficAnalysisPage
            onReplay={handleReplay}
            busyAction={busyAction}
            lastWsEventAt={lastWsEventAt}
          />
        );
      case "shap":
        return (
          <ExplainabilityPage
            selectedFlowId={selectedFlowId}
            onSelectFlow={setSelectedFlowId}
            onReplay={handleReplay}
            busyAction={busyAction}
          />
        );
      case "models":
        return <ModelPerformancePage onModelSwitched={refreshOverview} />;
      case "health":
        return <SystemHealthPage />;
      case "settings":
        return (
          <SettingsPage
            activeModel={overview?.active_model}
            pollMs={pollMs}
            onChangePollMs={setPollMs}
            monitoring={overview?.monitoring}
            onToggleMonitor={handleToggleMonitor}
            onReplay={handleReplay}
            onClear={handleClear}
            onModelSwitched={refreshOverview}
          />
        );
      default:
        return null;
    }
  };

  return (
    <Layout
      activePage={activePage}
      onNavigate={setActivePage}
      backendStatus={backendStatus}
      wsStatus={wsStatus}
      monitoringActive={Boolean(overview?.monitoring?.active)}
      activeModel={overview?.active_model}
      alertCount={overview?.malicious_count ?? 0}
    >
      <ErrorBanner error={error} onRetry={refreshOverview} />
      {renderPage()}
    </Layout>
  );
}
