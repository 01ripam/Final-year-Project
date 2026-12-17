"""
Unit / API integration tests for Enterprise NIDS dashboard endpoints.
Uses FastAPI TestClient against real registered models and real test.parquet data.
"""

import os
import sys

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.api.main import app
from src.api.dashboard_service import telemetry_store


def test_health_stats_models():
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        data = r_health.json()
        assert data["checks"]["model_loaded"] is True

        r_stats = client.get("/stats")
        assert r_stats.status_code == 200
        assert "active_model" in r_stats.json()

        r_models = client.get("/models")
        assert r_models.status_code == 200
        names = [m["name"] for m in r_models.json()["models"]]
        assert "lightgbm-v1.0" in names
        assert "pytorch-mlp-v1.0" in names


def test_replay_flows_analytics_and_real_shap():
    telemetry_store.clear()
    with TestClient(app) as client:
        # Ensure active model is LightGBM for native TreeSHAP
        r_switch = client.post("/api/models/active", json={"model_name": "lightgbm-v1.0"})
        assert r_switch.status_code == 200
        assert r_switch.json()["active_model"] == "lightgbm-v1.0"

        # Empty overview check
        r_empty = client.get("/api/overview")
        assert r_empty.status_code == 200
        assert r_empty.json()["total_flows_processed"] == 0

        # Replay 10 real synthetic flows from test.parquet
        r_replay = client.post("/api/replay", json={"count": 10, "label_filter": "ALL"})
        assert r_replay.status_code == 200
        assert r_replay.json()["replayed_count"] == 10
        assert r_replay.json()["data_source"] in {"synthetic_test_parquet", "cicids2017_test_parquet"}

        # Verify overview reflects 10 flows
        r_ov = client.get("/api/overview")
        assert r_ov.status_code == 200
        ov = r_ov.json()
        assert ov["total_flows_processed"] == 10
        assert ov["normal_count"] + ov["malicious_count"] == 10

        # Verify flows pagination and extract one flow_id
        r_flows = client.get("/api/flows?limit=5&offset=0")
        assert r_flows.status_code == 200
        flows_data = r_flows.json()
        assert flows_data["total"] == 10
        assert len(flows_data["items"]) == 5
        flow_id = flows_data["items"][0]["flow_id"]

        # Verify real TreeSHAP explanation works for LightGBM
        r_shap = client.get(f"/api/explain/{flow_id}")
        assert r_shap.status_code == 200
        shap_payload = r_shap.json()["shap"]
        assert shap_payload["available"] is True
        assert "TreeExplainer" in shap_payload["explainer_type"]
        assert len(shap_payload["contributions"]) == 15

        # Verify PyTorch honestly reports SHAP unavailable (no DummySHAP fabrication)
        r_pt_shap = client.get(f"/api/explain/{flow_id}?model_name=pytorch-mlp-v1.0")
        assert r_pt_shap.status_code == 200
        assert r_pt_shap.json()["shap"]["available"] is False

        # Verify analytics
        r_analytics = client.get("/api/analytics")
        assert r_analytics.status_code == 200
        assert r_analytics.json()["has_data"] is True
        assert r_analytics.json()["total_flows"] == 10


def test_predict_and_model_evaluation_and_system_health():
    telemetry_store.clear()
    with TestClient(app) as client:
        r_sample = client.get("/api/sample-flow")
        assert r_sample.status_code == 200
        sample = r_sample.json()["vector"]

        r_pred = client.post("/predict", json=sample)
        assert r_pred.status_code == 200
        pred = r_pred.json()
        assert pred["flow_id"] == sample["flow_id"]
        assert "predicted_class" in pred
        assert "confidence" in pred

        r_eval = client.get("/api/models/evaluation")
        assert r_eval.status_code == 200
        ev = r_eval.json()
        assert ev["available"] is True
        assert ev["dataset"]["num_samples"] > 0
        assert len(ev["models"]) >= 2

        r_sys = client.get("/api/system/health")
        assert r_sys.status_code == 200
        comp_ids = {c["id"] for c in r_sys.json()["components"]}
        assert {"api", "ml_inference", "shap_xai", "database", "message_queue", "network_capture", "feature_extractor"}.issubset(comp_ids)

        r_mon_start = client.post("/api/monitor/start", json={"interval_sec": 0.5, "batch_size": 1})
        assert r_mon_start.status_code == 200
        assert r_mon_start.json()["active"] is True

        r_mon_stop = client.post("/api/monitor/stop")
        assert r_mon_stop.status_code == 200
        assert r_mon_stop.json()["active"] is False
