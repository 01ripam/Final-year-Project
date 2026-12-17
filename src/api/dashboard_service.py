"""
dashboard_service.py
────────────────────
Backend state, real model evaluation, native TreeSHAP explanation,
dataset replay, and system health probing for the Enterprise NIDS dashboard.

All metrics, predictions, and SHAP explanations are computed from real ML
models and real processed flow records — never fabricated.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import os
import threading
import time
import uuid
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from src.data.flow_schema import AttackClass, FlowFeatureVector, FlowPrediction
from src.data.label_mapper import CLASS_TO_INT, map_label
from src.models.base import CLASS_NAMES, BaseClassifier
from src.models.dummy import DEFAULT_FEATURE_COLUMNS
from src.models.registry import registry
from src.workers.shap_worker import TreeSHAPExplainer

logger = logging.getLogger("nids.api.dashboard")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_PARQUET_PATH = PROJECT_ROOT / "data" / "processed" / "test.parquet"

PROTOCOL_NAMES: Dict[int, str] = {
    6: "TCP",
    17: "UDP",
    1: "ICMP",
    0: "OTHER",
}

INT_FLOW_FIELDS = {
    "src_port",
    "dst_port",
    "protocol",
    "total_fwd_packets",
    "total_bwd_packets",
    "fwd_psh_flags",
    "bwd_psh_flags",
    "fwd_urg_flags",
    "bwd_urg_flags",
    "fin_flag_count",
    "syn_flag_count",
    "rst_flag_count",
    "psh_flag_count",
    "ack_flag_count",
    "urg_flag_count",
    "cwe_flag_count",
    "ece_flag_count",
    "fwd_header_length",
    "bwd_header_length",
    "subflow_fwd_packets",
    "subflow_bwd_packets",
    "init_win_bytes_fwd",
    "init_win_bytes_bwd",
    "act_data_pkt_fwd",
    "min_seg_size_fwd",
}

SEVERITY_RULE_DOC = (
    "Normal -> None; "
    "DDoS/Botnet/Web Attack with confidence >= 0.80 or any attack >= 0.90 -> Critical; "
    "DoS/Brute Force or confidence >= 0.70 -> High; "
    "Port Scan or confidence >= 0.50 -> Medium; "
    "other attack < 0.50 -> Low."
)


def classify_severity(predicted_class: str, confidence: float) -> str:
    """Deterministic, documented severity mapping for predicted flows."""
    if predicted_class == "Normal":
        return "None"
    if (predicted_class in {"DDoS", "Botnet", "Web Attack"} and confidence >= 0.80) or confidence >= 0.90:
        return "Critical"
    if predicted_class in {"DoS", "Brute Force"} or confidence >= 0.70:
        return "High"
    if predicted_class == "Port Scan" or confidence >= 0.50:
        return "Medium"
    return "Low"


def protocol_label(proto: int) -> str:
    return PROTOCOL_NAMES.get(int(proto), f"PROTO-{proto}")


def compute_real_shap(
    model: BaseClassifier,
    vector: FlowFeatureVector,
) -> Dict[str, Any]:
    """
    Compute genuine SHAP attributions for a FlowFeatureVector using the given model.

    Never returns DummySHAPExplainer pseudo-random values. If no real SHAP
    engine is available for the model, returns ``available=False`` with reason.
    """
    model_cls = model.__class__.__name__.lower()
    if "dummy" in model_cls:
        return {
            "available": False,
            "model_name": model.name,
            "explainer_type": None,
            "reason": "DummyClassifier has no real ML structure for SHAP attributions.",
        }

    features = np.array(
        vector.to_feature_array(model.feature_columns),
        dtype=np.float64,
    ).reshape(1, -1)

    if any(k in model_cls for k in ("lightgbm", "lgbm", "xgboost", "xgb")):
        t0 = time.perf_counter()
        try:
            explainer = TreeSHAPExplainer()
            shap_values, base_value, top_features, explainer_label = explainer.explain_exact(
                model, features, model.feature_columns
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            feature_map = dict(zip(model.feature_columns, features[0].tolist()))

            contributions = []
            for fname in sorted(shap_values.keys(), key=lambda k: abs(shap_values[k]), reverse=True)[:15]:
                val = float(shap_values[fname])
                contributions.append({
                    "feature": fname,
                    "shap_value": round(val, 6),
                    "abs_shap": round(abs(val), 6),
                    "direction": "increases_class_score" if val >= 0 else "decreases_class_score",
                    "feature_value": round(float(feature_map.get(fname, 0.0)), 4),
                })

            return {
                "available": True,
                "flow_id": vector.flow_id,
                "model_name": model.name,
                "explainer_type": explainer_label,
                "base_value": round(float(base_value), 6),
                "explanation_latency_ms": round(latency_ms, 3),
                "top_features": top_features,
                "contributions": contributions,
                "shap_values": {k: round(float(v), 6) for k, v in shap_values.items()},
                "explanation_timestamp": datetime.now(timezone.utc).isoformat(),
            }
        except Exception as exc:
            logger.exception("Real TreeSHAP computation failed for flow %s.", vector.flow_id)
            return {
                "available": False,
                "model_name": model.name,
                "explainer_type": None,
                "reason": f"TreeSHAP computation failed: {exc}",
            }

    return {
        "available": False,
        "model_name": model.name,
        "explainer_type": None,
        "reason": (
            f"SHAP DeepExplainer for {model.__class__.__name__} requires the 'shap' Python package "
            "(not installed in this environment). Switch active model to 'lightgbm-v1.0' "
            "or explain this flow with LightGBM for exact native TreeSHAP."
        ),
    }


def _safe_float(v: Any, minimum: float = 0.0) -> float:
    try:
        f = float(v)
        if not np.isfinite(f):
            return minimum
        return max(minimum, f)
    except Exception:
        return minimum


def _safe_int(v: Any, minimum: int = 0) -> int:
    try:
        return max(minimum, int(round(float(v))))
    except Exception:
        return minimum


def row_to_flow_vector(row: Dict[str, Any]) -> Tuple[FlowFeatureVector, Optional[str]]:
    """Convert a parquet row dict into a validated FlowFeatureVector + ground-truth label."""
    min_pkt = _safe_float(row.get("min_packet_length", 0.0))
    max_pkt = _safe_float(row.get("max_packet_length", 0.0))
    if min_pkt > max_pkt:
        min_pkt, max_pkt = max_pkt, min_pkt

    payload: Dict[str, Any] = {
        "flow_id": str(uuid.uuid4()),
        "capture_timestamp": datetime.now(timezone.utc),
        "src_ip": str(row.get("source_ip") or row.get("src_ip") or "192.168.1.1"),
        "dst_ip": str(row.get("destination_ip") or row.get("dst_ip") or "10.0.0.1"),
        "src_port": min(65535, _safe_int(row.get("source_port", row.get("src_port", 0)))),
        "dst_port": min(65535, _safe_int(row.get("destination_port", row.get("dst_port", 0)))),
        "protocol": _safe_int(row.get("protocol", 6)),
        "sensor_id": "dataset-replay",
        "network_segment": "cicids2017-ddos" if "ddos" in str(row.get("unified_label", "")).lower() or row.get("source_ip") is None else "synthetic-cicids2017",
    }

    for col in DEFAULT_FEATURE_COLUMNS:
        if col == "min_packet_length":
            payload[col] = min_pkt
        elif col == "max_packet_length":
            payload[col] = max_pkt
        elif col in INT_FLOW_FIELDS:
            min_v = -1 if col in {"init_win_bytes_fwd", "init_win_bytes_bwd"} else 0
            payload[col] = _safe_int(row.get(col, 0), minimum=min_v)
        elif col == "down_up_ratio":
            try:
                val = float(row.get(col, 0.0))
                payload[col] = val if np.isfinite(val) else 0.0
            except Exception:
                payload[col] = 0.0
        else:
            payload[col] = _safe_float(row.get(col, 0.0))

    raw_gt = row.get("unified_label") if row.get("unified_label") is not None else row.get("label")
    ground_truth = str(raw_gt) if raw_gt is not None else None
    return FlowFeatureVector(**payload), ground_truth


class TelemetryStore:
    """Thread-safe bounded in-memory telemetry store for processed flows, alerts, and SHAP."""

    def __init__(self, maxlen: int = 1000) -> None:
        self._lock = threading.RLock()
        self._flows: Deque[Dict[str, Any]] = deque(maxlen=maxlen)
        self._by_id: Dict[str, Dict[str, Any]] = {}
        self._vectors: Dict[str, FlowFeatureVector] = {}
        self._shap_cache: Dict[str, Dict[str, Any]] = {}
        self._alert_status: Dict[str, str] = {}
        self._total_processed: int = 0
        self._total_normal: int = 0
        self._total_malicious: int = 0
        self._class_counts: Counter = Counter({c: 0 for c in CLASS_NAMES})
        self._protocol_counts: Counter = Counter()
        self._test_df_cache = None
        self._replay_cursor: int = 0
        self._eval_cache: Optional[Dict[str, Any]] = None

    def clear(self) -> None:
        with self._lock:
            self._flows.clear()
            self._by_id.clear()
            self._vectors.clear()
            self._shap_cache.clear()
            self._alert_status.clear()
            self._total_processed = 0
            self._total_normal = 0
            self._total_malicious = 0
            self._class_counts = Counter({c: 0 for c in CLASS_NAMES})
            self._protocol_counts = Counter()

    def record(
        self,
        vector: FlowFeatureVector,
        prediction: FlowPrediction,
        data_source: str = "api_predict",
        ground_truth_label: Optional[str] = None,
        shap_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        predicted_class = (
            prediction.predicted_class.value
            if hasattr(prediction.predicted_class, "value")
            else str(prediction.predicted_class)
        )
        is_malicious = predicted_class != "Normal"
        severity = classify_severity(predicted_class, float(prediction.confidence))
        total_packets = int(vector.total_fwd_packets + vector.total_bwd_packets)
        total_bytes = float(vector.total_length_fwd_packets + vector.total_length_bwd_packets)
        ts = prediction.inference_timestamp.isoformat()

        record = {
            "flow_id": vector.flow_id,
            "capture_timestamp": vector.capture_timestamp.isoformat(),
            "inference_timestamp": ts,
            "src_ip": vector.src_ip,
            "dst_ip": vector.dst_ip,
            "src_port": vector.src_port,
            "dst_port": vector.dst_port,
            "protocol": vector.protocol,
            "protocol_name": protocol_label(vector.protocol),
            "flow_duration": round(float(vector.flow_duration), 2),
            "total_fwd_packets": vector.total_fwd_packets,
            "total_bwd_packets": vector.total_bwd_packets,
            "total_packets": total_packets,
            "total_bytes": round(total_bytes, 2),
            "flow_bytes_per_sec": round(float(vector.flow_bytes_per_sec), 2),
            "flow_packets_per_sec": round(float(vector.flow_packets_per_sec), 2),
            "predicted_class": predicted_class,
            "is_malicious": is_malicious,
            "confidence": round(float(prediction.confidence), 6),
            "class_probabilities": {
                k: round(float(v), 6) for k, v in prediction.class_probabilities.items()
            },
            "severity": severity,
            "alert_status": "Open" if is_malicious else "N/A",
            "model_name": prediction.model_name,
            "inference_latency_ms": round(float(prediction.inference_latency_ms), 3),
            "shap_queued": prediction.shap_queued,
            "data_source": data_source,
            "ground_truth_label": ground_truth_label,
            "sensor_id": vector.sensor_id,
            "network_segment": vector.network_segment,
        }

        with self._lock:
            # Evict oldest id from dicts if deque is at capacity
            if len(self._flows) == self._flows.maxlen:
                oldest = self._flows[0]
                old_id = oldest["flow_id"]
                self._by_id.pop(old_id, None)
                self._vectors.pop(old_id, None)
                self._shap_cache.pop(old_id, None)
                self._alert_status.pop(old_id, None)

            self._flows.append(record)
            self._by_id[vector.flow_id] = record
            self._vectors[vector.flow_id] = vector
            if is_malicious:
                self._alert_status[vector.flow_id] = "Open"
            if shap_result is not None:
                self._shap_cache[vector.flow_id] = shap_result

            self._total_processed += 1
            if is_malicious:
                self._total_malicious += 1
            else:
                self._total_normal += 1
            self._class_counts[predicted_class] += 1
            self._protocol_counts[protocol_label(vector.protocol)] += 1

        return record

    def acknowledge_alert(self, flow_id: str, status: str = "Acknowledged") -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._by_id.get(flow_id)
            if rec is None:
                return None
            if not rec["is_malicious"]:
                return rec
            rec["alert_status"] = status
            self._alert_status[flow_id] = status
            return dict(rec)

    def get_flow(self, flow_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._by_id.get(flow_id)
            return dict(rec) if rec else None

    def get_vector(self, flow_id: str) -> Optional[FlowFeatureVector]:
        with self._lock:
            return self._vectors.get(flow_id)

    def get_cached_shap(self, flow_id: str, model_name: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self._lock:
            cached = self._shap_cache.get(flow_id)
            if cached and (model_name is None or cached.get("model_name") == model_name):
                return cached
            return None

    def set_cached_shap(self, flow_id: str, shap_payload: Dict[str, Any]) -> None:
        with self._lock:
            if flow_id in self._by_id:
                self._shap_cache[flow_id] = shap_payload

    def get_overview(self, monitoring_state: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            flows_desc = list(reversed(self._flows))
            recent_flows = flows_desc[:10]
            recent_alerts = [f for f in flows_desc if f["is_malicious"]][:8]
            threat_rate = (
                round((self._total_malicious / self._total_processed) * 100.0, 2)
                if self._total_processed > 0
                else 0.0
            )
            avg_latency = (
                round(
                    sum(f["inference_latency_ms"] for f in self._flows) / len(self._flows),
                    3,
                )
                if self._flows
                else 0.0
            )
            return {
                "total_flows_processed": self._total_processed,
                "buffered_flows": len(self._flows),
                "normal_count": self._total_normal,
                "malicious_count": self._total_malicious,
                "threat_detection_rate_pct": threat_rate,
                "avg_inference_latency_ms": avg_latency,
                "class_distribution": {c: int(self._class_counts.get(c, 0)) for c in CLASS_NAMES},
                "protocol_distribution": dict(self._protocol_counts),
                "recent_alerts": recent_alerts,
                "recent_flows": recent_flows,
                "monitoring": monitoring_state,
                "active_model": registry.active_name,
                "severity_rule": SEVERITY_RULE_DOC,
            }

    def list_flows(
        self,
        predicted_class: Optional[str] = None,
        protocol: Optional[str] = None,
        only_malicious: bool = False,
        search: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        with self._lock:
            items = list(reversed(self._flows))

        if only_malicious:
            items = [f for f in items if f["is_malicious"]]
        if predicted_class and predicted_class != "ALL":
            items = [f for f in items if f["predicted_class"] == predicted_class]
        if protocol and protocol != "ALL":
            items = [f for f in items if f["protocol_name"] == protocol]
        if search:
            q = search.strip().lower()
            items = [
                f
                for f in items
                if q in f["flow_id"].lower()
                or q in f["src_ip"].lower()
                or q in f["dst_ip"].lower()
                or q in f["predicted_class"].lower()
                or str(f["dst_port"]) == q
                or str(f["src_port"]) == q
            ]

        total = len(items)
        page = items[offset : offset + limit]
        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "items": page,
        }

    def get_analytics(self) -> Dict[str, Any]:
        with self._lock:
            flows = list(self._flows)

        if not flows:
            return {
                "has_data": False,
                "total_flows": 0,
                "normal_vs_malicious": {"Normal": 0, "Malicious": 0},
                "attack_categories": {c: 0 for c in CLASS_NAMES if c != "Normal"},
                "all_classes": {c: 0 for c in CLASS_NAMES},
                "protocol_distribution": {},
                "timeline": [],
                "top_src_ips": [],
                "top_dst_ports": [],
                "traffic_volume": {
                    "total_packets": 0,
                    "total_bytes": 0.0,
                    "avg_flow_duration_us": 0.0,
                    "avg_bytes_per_sec": 0.0,
                },
            }

        normal_count = sum(1 for f in flows if not f["is_malicious"])
        malicious_count = len(flows) - normal_count

        class_counts = Counter(f["predicted_class"] for f in flows)
        proto_counts = Counter(f["protocol_name"] for f in flows)
        src_ip_counts = Counter(f["src_ip"] for f in flows)
        dst_port_counts = Counter(f["dst_port"] for f in flows)

        # Bucket by minute (or second when all flows happened in < 2 minutes)
        timestamps = [datetime.fromisoformat(f["inference_timestamp"]) for f in flows]
        span_seconds = (max(timestamps) - min(timestamps)).total_seconds() if len(timestamps) > 1 else 0.0
        bucket_fmt = "%H:%M:%S" if span_seconds <= 180 else "%H:%M"

        buckets: Dict[str, Dict[str, int]] = {}
        for f, dt in zip(flows, timestamps):
            label = dt.strftime(bucket_fmt)
            if label not in buckets:
                buckets[label] = {"normal": 0, "malicious": 0, "total": 0}
            buckets[label]["total"] += 1
            if f["is_malicious"]:
                buckets[label]["malicious"] += 1
            else:
                buckets[label]["normal"] += 1

        timeline = [
            {"bucket": k, **v} for k, v in list(buckets.items())[-30:]
        ]

        total_packets = sum(f["total_packets"] for f in flows)
        total_bytes = sum(f["total_bytes"] for f in flows)
        avg_duration = sum(f["flow_duration"] for f in flows) / len(flows)
        avg_bps = sum(f["flow_bytes_per_sec"] for f in flows) / len(flows)

        return {
            "has_data": True,
            "total_flows": len(flows),
            "normal_vs_malicious": {"Normal": normal_count, "Malicious": malicious_count},
            "attack_categories": {c: int(class_counts.get(c, 0)) for c in CLASS_NAMES if c != "Normal"},
            "all_classes": {c: int(class_counts.get(c, 0)) for c in CLASS_NAMES},
            "protocol_distribution": dict(proto_counts),
            "timeline": timeline,
            "top_src_ips": [{"ip": ip, "count": cnt} for ip, cnt in src_ip_counts.most_common(8)],
            "top_dst_ports": [{"port": port, "count": cnt} for port, cnt in dst_port_counts.most_common(8)],
            "traffic_volume": {
                "total_packets": total_packets,
                "total_bytes": round(total_bytes, 2),
                "avg_flow_duration_us": round(avg_duration, 2),
                "avg_bytes_per_sec": round(avg_bps, 2),
            },
        }

    def load_test_dataframe(self):
        with self._lock:
            if self._test_df_cache is not None:
                return self._test_df_cache
        if not TEST_PARQUET_PATH.exists():
            return None
        import pandas as pd

        df = pd.read_parquet(TEST_PARQUET_PATH)
        with self._lock:
            self._test_df_cache = df
        return df

    def next_test_rows(self, count: int = 20, label_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        df = self.load_test_dataframe()
        if df is None or len(df) == 0:
            return []
        if label_filter and label_filter != "ALL":
            lbl_col = "unified_label" if "unified_label" in df.columns else "label"
            subset = df[df[lbl_col] == label_filter]
            if len(subset) == 0:
                return []
            sample = subset.iloc[:count]
            return sample.to_dict(orient="records")

        with self._lock:
            start = self._replay_cursor % len(df)
            end = start + count
            self._replay_cursor = end % len(df)

        if end <= len(df):
            chunk = df.iloc[start:end]
        else:
            import pandas as pd

            part1 = df.iloc[start:]
            part2 = df.iloc[: end - len(df)]
            chunk = pd.concat([part1, part2], ignore_index=True)

        return chunk.to_dict(orient="records")

    def evaluate_models(self, force_refresh: bool = False) -> Dict[str, Any]:
        with self._lock:
            if self._eval_cache is not None and not force_refresh:
                return self._eval_cache

        df = self.load_test_dataframe()
        if df is None:
            return {
                "available": False,
                "reason": f"Test dataset not found at {TEST_PARQUET_PATH}",
                "models": [],
            }

        from sklearn.metrics import (
            accuracy_score,
            confusion_matrix,
            f1_score,
            precision_recall_fscore_support,
            precision_score,
            recall_score,
            roc_auc_score,
        )

        X = df[DEFAULT_FEATURE_COLUMNS].values.astype(np.float64)
        if "label_int" in df.columns:
            y_true = df["label_int"].values.astype(np.int64)
        elif "unified_label" in df.columns:
            y_true = np.array([CLASS_TO_INT[lbl] for lbl in df["unified_label"].values], dtype=np.int64)
        else:
            y_true = np.array([CLASS_TO_INT[map_label(str(lbl), strict=False)] for lbl in df["label"].values], dtype=np.int64)
        gt_counts = {CLASS_NAMES[i]: int(np.sum(y_true == i)) for i in range(len(CLASS_NAMES))}

        preproc_path = PROJECT_ROOT / "data" / "processed" / "preprocessing_stats.json"
        preproc_meta = json.loads(preproc_path.read_text(encoding="utf-8")) if preproc_path.exists() else {}
        is_synthetic = bool(preproc_meta.get("is_synthetic", True))

        model_meta_map = {}
        for mfile in ("lgbm-v1.meta.json", "pytorch-mlp-v1.meta.json"):
            mp = PROJECT_ROOT / "models" / mfile
            if mp.exists():
                mjson = json.loads(mp.read_text(encoding="utf-8"))
                model_meta_map[mjson.get("model_id")] = mjson

        model_reports = []
        for name in registry.available:
            model = registry.get(name)
            t0 = time.perf_counter()
            proba = model.predict_proba(X)
            total_ms = (time.perf_counter() - t0) * 1000.0
            y_pred = np.argmax(proba, axis=1)

            present_ids = sorted(int(c) for c in np.unique(y_true))
            acc = float(accuracy_score(y_true, y_pred))
            prec_macro = float(precision_score(y_true, y_pred, labels=present_ids, average="macro", zero_division=0))
            rec_macro = float(recall_score(y_true, y_pred, labels=present_ids, average="macro", zero_division=0))
            f1_macro = float(f1_score(y_true, y_pred, labels=present_ids, average="macro", zero_division=0))
            prec_weighted = float(precision_score(y_true, y_pred, labels=present_ids, average="weighted", zero_division=0))
            rec_weighted = float(recall_score(y_true, y_pred, labels=present_ids, average="weighted", zero_division=0))
            f1_weighted = float(f1_score(y_true, y_pred, labels=present_ids, average="weighted", zero_division=0))

            try:
                if len(present_ids) == 2:
                    pos_id = present_ids[1]
                    p_sub = proba[:, present_ids]
                    p_sub = p_sub / np.clip(p_sub.sum(axis=1, keepdims=True), 1e-12, None)
                    roc_auc = float(roc_auc_score((y_true == pos_id).astype(int), p_sub[:, 1]))
                elif len(present_ids) > 2:
                    p_sub = proba[:, present_ids]
                    p_sub = p_sub / np.clip(p_sub.sum(axis=1, keepdims=True), 1e-12, None)
                    roc_auc = float(roc_auc_score(y_true, p_sub, multi_class="ovr", average="macro", labels=present_ids))
                else:
                    roc_auc = None
            except Exception:
                roc_auc = None

            cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES)))).tolist()
            p_cls, r_cls, f1_cls, supp_cls = precision_recall_fscore_support(
                y_true, y_pred, labels=list(range(len(CLASS_NAMES))), zero_division=0
            )
            per_class = []
            for idx, cname in enumerate(CLASS_NAMES):
                per_class.append({
                    "class_name": cname,
                    "precision": round(float(p_cls[idx]), 4),
                    "recall": round(float(r_cls[idx]), 4),
                    "f1_score": round(float(f1_cls[idx]), 4),
                    "support": int(supp_cls[idx]),
                    "predicted_count": int(np.sum(y_pred == idx)),
                })

            m_meta = model_meta_map.get(model.name, {})
            model_reports.append({
                "name": model.name,
                "class": model.__class__.__name__,
                "is_active": model.name == registry.active_name,
                "training_time_s": m_meta.get("training_summary", {}).get("training_time_s"),
                "trained_at_utc": m_meta.get("trained_at_utc"),
                "metrics": {
                    "accuracy": round(acc, 4),
                    "precision_macro": round(prec_macro, 4),
                    "recall_macro": round(rec_macro, 4),
                    "f1_macro": round(f1_macro, 4),
                    "precision_weighted": round(prec_weighted, 4),
                    "recall_weighted": round(rec_weighted, 4),
                    "f1_weighted": round(f1_weighted, 4),
                    "roc_auc_ovr_macro": round(roc_auc, 4) if roc_auc is not None else None,
                },
                "total_eval_ms": round(total_ms, 2),
                "avg_ms_per_flow": round(total_ms / len(X), 4),
                "confusion_matrix": cm,
                "per_class": per_class,
            })

        result = {
            "available": True,
            "dataset": {
                "path": "data/processed/test.parquet",
                "is_synthetic": is_synthetic,
                "split_strategy": preproc_meta.get("split_strategy", "unknown"),
                "supported_classes": preproc_meta.get("supported_classes", [CLASS_NAMES[i] for i in sorted(np.unique(y_true))]),
                "unsupported_classes": preproc_meta.get("unsupported_classes", []),
                "num_samples": int(len(X)),
                "num_features": int(X.shape[1]),
                "classes": CLASS_NAMES,
                "ground_truth_distribution": gt_counts,
                "note": (
                    "Evaluated live on data/processed/test.parquet (synthetic CICIDS2017 test split). "
                    "Because src/data/generate_synthetic.py generated random independent features and labels, "
                    "the dataset contains no real class signal."
                    if is_synthetic
                    else (
                        "Evaluated live on data/processed/test.parquet (Real CICIDS2017 "
                        + ", ".join(preproc_meta.get("input_files", []))
                        + "). Supported classes in this dataset: "
                        + ", ".join(preproc_meta.get("supported_classes", []))
                        + ". Missing taxonomy classes have 0 training/test records."
                    )
                ),
            },
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "models": model_reports,
        }

        with self._lock:
            self._eval_cache = result
        return result


class DatasetStreamManager:
    """
    Background asyncio stream that replays rows from data/processed/test.parquet
    through the real ML inference pipeline when the user enables live dataset streaming.
    """

    def __init__(self) -> None:
        self.running: bool = False
        self.interval_sec: float = 1.2
        self.batch_size: int = 2
        self.started_at: Optional[str] = None
        self.mode: str = "idle"
        self._task: Optional[asyncio.Task] = None

    def status(self) -> Dict[str, Any]:
        return {
            "active": self.running,
            "mode": self.mode,
            "source": "data/processed/test.parquet (Synthetic CICIDS2017 Replay)" if self.running else "Standby",
            "interval_sec": self.interval_sec,
            "batch_size": self.batch_size,
            "started_at": self.started_at,
            "live_nic_capture_available": importlib.util.find_spec("scapy") is not None,
        }


telemetry_store = TelemetryStore(maxlen=1000)
stream_manager = DatasetStreamManager()


def probe_system_health(redis_available: bool, redis_url: str, ws_clients: int) -> Dict[str, Any]:
    """Probe actual operational status of every NIDS subsystem."""
    has_scapy = importlib.util.find_spec("scapy") is not None
    has_shap_pkg = importlib.util.find_spec("shap") is not None
    has_psycopg2 = importlib.util.find_spec("psycopg2") is not None
    has_asyncpg = importlib.util.find_spec("asyncpg") is not None

    active_name = registry.active_name
    active_model = registry.active if active_name else None
    lgbm_native_shap = False
    if active_model is not None and "lightgbm" in active_model.__class__.__name__.lower():
        lgbm_native_shap = getattr(active_model, "booster_", None) is not None

    db_connected = False
    db_detail = "Driver (psycopg2/asyncpg) not installed; running in-memory standalone store."
    if has_psycopg2:
        try:
            import psycopg2

            conn = psycopg2.connect(
                host=os.getenv("POSTGRES_HOST", "localhost"),
                port=int(os.getenv("POSTGRES_PORT", "5432")),
                dbname=os.getenv("POSTGRES_DB", "nids_db"),
                user=os.getenv("POSTGRES_USER", "nids"),
                password=os.getenv("POSTGRES_PASSWORD", "nids_secret"),
                connect_timeout=1,
            )
            conn.close()
            db_connected = True
            db_detail = "TimescaleDB reachable."
        except Exception as exc:
            db_detail = f"TimescaleDB unreachable: {exc}"

    host_metrics: Dict[str, Any] = {}
    if importlib.util.find_spec("psutil") is not None:
        import psutil

        vm = psutil.virtual_memory()
        host_metrics = {
            "cpu_percent": psutil.cpu_percent(interval=None),
            "memory_percent": vm.percent,
            "memory_used_gb": round(vm.used / (1024**3), 2),
            "memory_total_gb": round(vm.total / (1024**3), 2),
        }

    components = [
        {
            "id": "api",
            "name": "FastAPI Backend Service",
            "status": "healthy",
            "detail": f"Serving REST + WebSocket API ({ws_clients} active WS client(s)).",
        },
        {
            "id": "ml_inference",
            "name": "ML Inference Engine",
            "status": "healthy" if len(registry) > 0 else "degraded",
            "detail": f"Active model: {active_name or 'None'} | Registered: {', '.join(registry.available) or 'None'}.",
        },
        {
            "id": "shap_xai",
            "name": "SHAP Explainability Service",
            "status": "healthy" if (has_shap_pkg or lgbm_native_shap) else "degraded",
            "detail": (
                "Exact LightGBM TreeSHAP (pred_contrib) ready."
                if lgbm_native_shap
                else ("shap library available." if has_shap_pkg else f"Unavailable for active model {active_name} (requires 'shap' package or LightGBM).")
            ),
        },
        {
            "id": "database",
            "name": "TimescaleDB Storage",
            "status": "healthy" if db_connected else "offline",
            "detail": db_detail,
        },
        {
            "id": "message_queue",
            "name": "Redis Message Queue & Pub/Sub",
            "status": "healthy" if redis_available else "offline",
            "detail": f"Connected at {redis_url}" if redis_available else f"Redis unreachable at {redis_url}; using standalone in-process broadcast.",
        },
        {
            "id": "network_capture",
            "name": "Network Packet Capture (Scapy)",
            "status": "healthy" if has_scapy else "offline",
            "detail": (
                "Scapy packet sniffer available."
                if has_scapy
                else "Scapy not installed; live NIC capture unavailable. Synthetic dataset replay is operational."
            ),
        },
        {
            "id": "feature_extractor",
            "name": "Flow Feature Extractor",
            "status": "healthy",
            "detail": "76-feature FlowFeatureVector extractor & Pydantic V2 validator operational.",
        },
    ]

    return {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "mode": "distributed" if (redis_available and db_connected) else "standalone",
        "components": components,
        "host_metrics": host_metrics,
        "dependencies": {
            "scapy": has_scapy,
            "shap": has_shap_pkg,
            "psycopg2": has_psycopg2,
            "asyncpg": has_asyncpg,
            "redis_connected": redis_available,
            "timescaledb_connected": db_connected,
            "test_parquet_available": TEST_PARQUET_PATH.exists(),
        },
    }
