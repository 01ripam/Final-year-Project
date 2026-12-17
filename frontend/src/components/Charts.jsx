import React from "react";
import {
  ArcElement,
  BarElement,
  CategoryScale,
  Chart as ChartJS,
  Filler,
  Legend,
  LineElement,
  LinearScale,
  PointElement,
  Tooltip,
} from "chart.js";
import { Bar, Doughnut, Line } from "react-chartjs-2";

ChartJS.register(
  ArcElement,
  BarElement,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Filler,
  Tooltip,
  Legend
);

const BASE_GRID = {
  color: "rgba(48, 58, 50, 0.55)",
};

const BASE_TICKS = {
  color: "#A0AAA0",
  font: { size: 11, family: "Inter, system-ui, sans-serif" },
};

const BASE_TOOLTIP = {
  backgroundColor: "#151A16",
  borderColor: "#38443B",
  borderWidth: 1,
  titleColor: "#F1F3EF",
  bodyColor: "#A0AAA0",
  padding: 10,
  cornerRadius: 6,
};

export function ClassDistributionChart({ distribution }) {
  const labels = Object.keys(distribution || {});
  const values = Object.values(distribution || {});
  const total = values.reduce((a, b) => a + b, 0);

  if (total === 0) {
    return null;
  }

  const colors = [
    "#78B88A", // Normal
    "#DE824F", // DoS
    "#D96868", // DDoS
    "#E5AD55", // Port Scan
    "#A69B6A", // Brute Force
    "#C27885", // Botnet
    "#B5C9A8", // Web Attack
  ];

  return (
    <div className="chart-box">
      <Doughnut
        data={{
          labels,
          datasets: [
            {
              data: values,
              backgroundColor: colors.slice(0, labels.length),
              borderColor: "#1A211C",
              borderWidth: 2,
            },
          ],
        }}
        options={{
          responsive: true,
          maintainAspectRatio: false,
          cutout: "65%",
          plugins: {
            tooltip: BASE_TOOLTIP,
            legend: {
              position: "right",
              labels: { color: "#A0AAA0", boxWidth: 11, padding: 12, font: { size: 11 } },
            },
          },
        }}
      />
    </div>
  );
}

export function SimpleBarChart({ labels, values, label = "Count", color = "#78B88A" }) {
  return (
    <div className="chart-box">
      <Bar
        data={{
          labels,
          datasets: [
            {
              label,
              data: values,
              backgroundColor: color,
              borderRadius: 4,
              maxBarThickness: 38,
            },
          ],
        }}
        options={{
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            tooltip: BASE_TOOLTIP,
            legend: { display: false },
          },
          scales: {
            x: { grid: { display: false }, ticks: BASE_TICKS },
            y: { beginAtZero: true, grid: BASE_GRID, ticks: { ...BASE_TICKS, precision: 0 } },
          },
        }}
      />
    </div>
  );
}

export function TrafficTimelineChart({ timeline = [] }) {
  return (
    <div className="chart-box">
      <Line
        data={{
          labels: timeline.map((t) => t.bucket),
          datasets: [
            {
              label: "Normal",
              data: timeline.map((t) => t.normal),
              borderColor: "#78B88A",
              backgroundColor: "rgba(120, 184, 138, 0.14)",
              borderWidth: 2,
              pointRadius: 2,
              fill: true,
              tension: 0.25,
            },
            {
              label: "Malicious",
              data: timeline.map((t) => t.malicious),
              borderColor: "#D96868",
              backgroundColor: "rgba(217, 104, 104, 0.14)",
              borderWidth: 2,
              pointRadius: 2,
              fill: true,
              tension: 0.25,
            },
          ],
        }}
        options={{
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            tooltip: BASE_TOOLTIP,
            legend: {
              labels: { color: "#A0AAA0", boxWidth: 11, font: { size: 11 } },
            },
          },
          scales: {
            x: { grid: { display: false }, ticks: BASE_TICKS },
            y: { beginAtZero: true, grid: BASE_GRID, ticks: { ...BASE_TICKS, precision: 0 } },
          },
        }}
      />
    </div>
  );
}

export function ModelComparisonChart({ models = [] }) {
  return (
    <div className="chart-box">
      <Bar
        data={{
          labels: ["Accuracy", "Precision (Macro)", "Recall (Macro)", "F1 (Macro)", "F1 (Weighted)"],
          datasets: models.map((m, idx) => ({
            label: m.name,
            data: [
              m.metrics.accuracy,
              m.metrics.precision_macro,
              m.metrics.recall_macro,
              m.metrics.f1_macro,
              m.metrics.f1_weighted,
            ],
            backgroundColor: idx === 0 ? "#78B88A" : "#B5C9A8",
            borderRadius: 4,
            maxBarThickness: 28,
          })),
        }}
        options={{
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            tooltip: BASE_TOOLTIP,
            legend: {
              labels: { color: "#A0AAA0", boxWidth: 11, font: { size: 11 } },
            },
          },
          scales: {
            x: { grid: { display: false }, ticks: BASE_TICKS },
            y: { min: 0, max: 1, grid: BASE_GRID, ticks: BASE_TICKS },
          },
        }}
      />
    </div>
  );
}

export function ShapDivergingBars({ contributions = [] }) {
  if (!contributions.length) return null;
  const maxAbs = Math.max(...contributions.map((c) => Math.abs(c.shap_value)), 1e-6);

  return (
    <div>
      <div className="shap-row" style={{ color: "var(--text-muted)", fontWeight: 600 }}>
        <span>Feature</span>
        <span>Raw Value</span>
        <span style={{ textAlign: "center" }}>
          SHAP Attribution (
          <span style={{ color: "var(--accent)" }}>− Lowers Score</span> ·{" "}
          <span style={{ color: "var(--critical)" }}>+ Raises Score</span>)
        </span>
        <span style={{ textAlign: "right" }}>SHAP Value</span>
      </div>
      {contributions.map((c) => {
        const pct = Math.min(48, (Math.abs(c.shap_value) / maxAbs) * 48);
        const isPos = c.shap_value >= 0;
        return (
          <div className="shap-row" key={c.feature}>
            <span className="mono" title={c.feature} style={{ overflow: "hidden", textOverflow: "ellipsis" }}>
              {c.feature}
            </span>
            <span className="mono" style={{ color: "var(--text-secondary)" }}>
              {c.feature_value}
            </span>
            <div className="shap-track">
              <div className="shap-zero" />
              <div
                className="shap-bar"
                style={{
                  width: `${Math.max(pct, 1.5)}%`,
                  left: isPos ? "50%" : `${50 - Math.max(pct, 1.5)}%`,
                  background: isPos ? "var(--critical)" : "var(--accent)",
                }}
              />
            </div>
            <span
              className="mono"
              style={{
                textAlign: "right",
                color: isPos ? "var(--critical)" : "var(--accent)",
              }}
            >
              {isPos ? "+" : ""}
              {c.shap_value.toFixed(4)}
            </span>
          </div>
        );
      })}
    </div>
  );
}
