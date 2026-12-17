import React, { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Bell,
  Cpu,
  HeartPulse,
  LayoutDashboard,
  Menu,
  Network,
  Radar,
  Settings,
  ShieldAlert,
  Sparkles,
  X,
} from "lucide-react";

export const NAV_ITEMS = [
  { id: "overview", label: "Overview", section: "Operations", icon: LayoutDashboard },
  { id: "live", label: "Live Network Monitoring", section: "Operations", icon: Activity },
  { id: "threats", label: "Threat Detection", section: "Operations", icon: ShieldAlert },
  { id: "alerts", label: "Alerts & Incidents", section: "Operations", icon: AlertTriangle },
  { id: "analytics", label: "Attack Analytics", section: "Intelligence", icon: BarChart3 },
  { id: "traffic", label: "Traffic Analysis", section: "Intelligence", icon: Network },
  { id: "shap", label: "Explainability / SHAP", section: "Intelligence", icon: Sparkles },
  { id: "models", label: "Model Performance", section: "Platform", icon: Cpu },
  { id: "health", label: "System Health", section: "Platform", icon: HeartPulse },
  { id: "settings", label: "Settings", section: "Platform", icon: Settings },
];

export function Layout({
  activePage,
  onNavigate,
  backendStatus,
  wsStatus,
  monitoringActive,
  activeModel,
  alertCount,
  children,
}) {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [clock, setClock] = useState(() => new Date());

  useEffect(() => {
    const timer = setInterval(() => setClock(new Date()), 1000);
    return () => clearInterval(timer);
  }, []);

  const currentNav = NAV_ITEMS.find((n) => n.id === activePage) || NAV_ITEMS[0];
  const sections = ["Operations", "Intelligence", "Platform"];

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? "open" : ""}`}>
        <div className="sidebar-brand">
          <div className="brand-mark">
            <Radar size={18} />
          </div>
          <div style={{ flex: 1, minWidth: 0 }}>
            <div className="brand-title">ML-NIDS SOC</div>
            <div className="brand-sub">Explainable Intrusion Detection</div>
          </div>
          {sidebarOpen ? (
            <button
              className="mobile-menu-btn"
              style={{ display: "inline-flex" }}
              onClick={() => setSidebarOpen(false)}
              aria-label="Close navigation"
            >
              <X size={16} />
            </button>
          ) : null}
        </div>

        <nav className="sidebar-nav" aria-label="SOC Navigation">
          {sections.map((section) => (
            <React.Fragment key={section}>
              <div className="nav-section-label">{section}</div>
              {NAV_ITEMS.filter((item) => item.section === section).map((item) => {
                const Icon = item.icon;
                const isActive = item.id === activePage;
                return (
                  <button
                    key={item.id}
                    type="button"
                    className={`nav-item ${isActive ? "active" : ""}`}
                    onClick={() => {
                      onNavigate(item.id);
                      setSidebarOpen(false);
                    }}
                  >
                    <span className="nav-item-left">
                      <Icon size={15} />
                      <span>{item.label}</span>
                    </span>
                    {item.id === "alerts" && alertCount > 0 ? (
                      <span className="nav-badge">{alertCount}</span>
                    ) : null}
                  </button>
                );
              })}
            </React.Fragment>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 5 }}>
            <span>Active Model</span>
            <span className="mono" style={{ color: "var(--accent-strong)" }}>
              {activeModel || "—"}
            </span>
          </div>
          <div style={{ display: "flex", justifyContent: "space-between" }}>
            <span>WebSocket</span>
            <span
              className="mono"
              style={{
                color: wsStatus === "connected" ? "var(--accent-strong)" : "var(--warning)",
              }}
            >
              {wsStatus}
            </span>
          </div>
        </div>
      </aside>

      <div className="main-column">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="mobile-menu-btn"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open navigation"
            >
              <Menu size={18} />
            </button>
            <div className="page-title-block">
              <h1>{currentNav.label}</h1>
              <p>Explainable Machine Learning-Based Network Intrusion Detection System</p>
            </div>
          </div>

          <div className="topbar-right">
            <span
              className={`status-pill ${monitoringActive ? "info" : ""}`}
              title="Flow Ingestion Status"
            >
              <span className="dot" />
              {monitoringActive ? "Stream: Dataset Replay Active" : "Monitor: Standby"}
            </span>

            <span
              className={`status-pill ${
                backendStatus === "connected"
                  ? "ok"
                  : backendStatus === "connecting"
                  ? "warn"
                  : "err"
              }`}
              title="FastAPI Backend Connectivity"
            >
              <span className="dot" />
              {backendStatus === "connected"
                ? "Backend Online"
                : backendStatus === "connecting"
                ? "Connecting..."
                : "Backend Disconnected"}
            </span>

            <button
              type="button"
              className={`status-pill ${alertCount > 0 ? "err" : ""}`}
              style={{ cursor: "pointer" }}
              onClick={() => onNavigate("alerts")}
              title="Open Malicious Alerts"
            >
              <Bell size={12} />
              <span className="mono">{alertCount}</span>
              <span>Alerts</span>
            </button>

            <span className="status-pill mono" title="Local System Time">
              {clock.toLocaleDateString()} {clock.toLocaleTimeString()}
            </span>
          </div>
        </header>

        <main className="page-content">{children}</main>
      </div>
    </div>
  );
}
