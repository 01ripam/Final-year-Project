/**
 * Unified API client for the Enterprise ML-NIDS FastAPI backend.
 * Uses relative paths so both Vite dev proxy and FastAPI static hosting work seamlessly.
 */

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function request(url, options = {}) {
  const res = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      detail = body.detail || body.message || detail;
    } catch {
      // ignore non-json error body
    }
    throw new ApiError(detail, res.status);
  }
  return res.json();
}

export const nidsApi = {
  getHealth: () => request("/health"),
  getStats: () => request("/stats"),
  getModels: () => request("/models"),
  getOverview: () => request("/api/overview"),
  getFlows: (params = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
    });
    return request(`/api/flows?${qs.toString()}`);
  },
  clearFlows: () => request("/api/flows/clear", { method: "POST" }),
  getAlerts: (params = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
    });
    return request(`/api/alerts?${qs.toString()}`);
  },
  acknowledgeAlert: (flowId) =>
    request(`/api/alerts/${encodeURIComponent(flowId)}/acknowledge`, {
      method: "POST",
    }),
  getAnalytics: () => request("/api/analytics"),
  explainFlow: (flowId, modelName = null) => {
    const qs = modelName ? `?model_name=${encodeURIComponent(modelName)}` : "";
    return request(`/api/explain/${encodeURIComponent(flowId)}${qs}`);
  },
  getModelEvaluation: (refresh = false) =>
    request(`/api/models/evaluation${refresh ? "?refresh=true" : ""}`),
  setActiveModel: (modelName) =>
    request("/api/models/active", {
      method: "POST",
      body: JSON.stringify({ model_name: modelName }),
    }),
  getSystemHealth: () => request("/api/system/health"),
  getSampleFlow: (labelFilter = "ALL") =>
    request(`/api/sample-flow?label_filter=${encodeURIComponent(labelFilter)}`),
  predictFlow: (vector) =>
    request("/predict", {
      method: "POST",
      body: JSON.stringify(vector),
    }),
  replayDataset: (count = 25, labelFilter = "ALL") =>
    request("/api/replay", {
      method: "POST",
      body: JSON.stringify({ count, label_filter: labelFilter }),
    }),
  startMonitor: (intervalSec = 1.2, batchSize = 2) =>
    request("/api/monitor/start", {
      method: "POST",
      body: JSON.stringify({ interval_sec: intervalSec, batch_size: batchSize }),
    }),
  stopMonitor: () => request("/api/monitor/stop", { method: "POST" }),
};

export function createAlertWebSocket({ onMessage, onStatusChange }) {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${protocol}//${window.location.host}/ws/alerts`;
  const ws = new WebSocket(wsUrl);

  ws.onopen = () => onStatusChange?.("connected");
  ws.onclose = () => onStatusChange?.("disconnected");
  ws.onerror = () => onStatusChange?.("error");
  ws.onmessage = (evt) => {
    try {
      const parsed = JSON.parse(evt.data);
      onMessage?.(parsed);
    } catch {
      // ignore plain text pong
    }
  };

  return ws;
}

export function formatTimestamp(iso) {
  if (!iso) return "—";
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso;
  return dt.toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function formatDateTime(iso) {
  if (!iso) return "—";
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso;
  return dt.toLocaleString();
}

export function formatNumber(n) {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
  return Number(n).toLocaleString();
}

export function formatBytes(bytes) {
  const val = Number(bytes || 0);
  if (val < 1024) return `${val.toFixed(0)} B`;
  if (val < 1024 * 1024) return `${(val / 1024).toFixed(1)} KB`;
  return `${(val / (1024 * 1024)).toFixed(2)} MB`;
}
