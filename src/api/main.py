"""
main.py
───────
FastAPI application — ML inference REST API + real-time WebSocket alert server.

Endpoints
─────────
  GET  /health          — Readiness probe (Redis + DB connectivity)
  GET  /stats           — Pipeline statistics (queue lengths, active model)
  POST /predict         — On-demand single-flow inference
  GET  /models          — List registered models
  WS   /ws/alerts       — Real-time alert stream (subscribes to Redis pub/sub)

Start
─────
  uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

Author : Person 4 — Platform & DevOps
Project: Enterprise NIDS — Week 2
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import redis as redis_lib
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# ── Path setup ────────────────────────────────────────────────────────────────
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.models.base import CLASS_NAMES
from src.models.registry import registry, load_default_models
from src.models.dummy import DummyClassifier
from src.data.flow_schema import (
    FlowFeatureVector,
    FlowPrediction,
    AttackClass,
)
from src.api.dashboard_service import (
    SEVERITY_RULE_DOC,
    compute_real_shap,
    probe_system_health,
    row_to_flow_vector,
    stream_manager,
    telemetry_store,
)

logger = logging.getLogger("nids.api")
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(levelname)s:     [%(name)s] %(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)

# ── Configuration ─────────────────────────────────────────────────────────────
REDIS_URL      = os.getenv("REDIS_URL", "redis://localhost:6379/0")
FLOW_QUEUE_KEY = os.getenv("FLOW_QUEUE_KEY", "flow:queue")
ALERTS_CHANNEL = "alerts"

# ── Redis connections & event loop ────────────────────────────────────────────
_redis: Optional[redis_lib.Redis] = None
_redis_available: bool = False
_app_loop: Optional[asyncio.AbstractEventLoop] = None
_FRONTEND_DIST = Path(_ROOT) / "frontend" / "dist"


def _get_redis() -> redis_lib.Redis:
    global _redis
    if _redis is None:
        _redis = redis_lib.from_url(
            REDIS_URL,
            decode_responses=True,
            socket_connect_timeout=1,
            socket_timeout=1,
            retry_on_timeout=False,
        )
    return _redis


# ─────────────────────────────────────────────────────────────────────────────
# Application Lifecycle
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(application: FastAPI):
    """Startup / shutdown hooks."""
    global _redis_available, _app_loop
    # ── Startup ───────────────────────────────────────────────────────────────
    _app_loop = asyncio.get_running_loop()
    logger.info("NIDS API starting up …")

    # Register models (trained models from disk if present, else fallback)
    if len(registry) == 0:
        load_default_models()
        logger.info(
            "Loaded models into registry: %s (active: %s)",
            registry.available,
            registry.active_name,
        )

    # Verify Redis connectivity
    try:
        _get_redis().ping()
        _redis_available = True
        logger.info("Redis connected: %s", REDIS_URL)
    except Exception:
        _redis_available = False
        logger.warning(
            "Redis not reachable at %s — operating in standalone mode (using in-process WebSocket broadcast).",
            REDIS_URL,
        )

    yield

    # ── Shutdown ──────────────────────────────────────────────────────────────
    logger.info("NIDS API shutting down …")
    stream_manager.running = False
    if stream_manager._task is not None and not stream_manager._task.done():
        stream_manager._task.cancel()
    if _redis is not None:
        _redis.close()


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI App
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Enterprise NIDS — ML Inference API",
    description=(
        "Real-time network intrusion detection system.\n\n"
        "Classifies network flows into 7 attack categories using ML models, "
        "with SHAP-based explainability and WebSocket alert streaming."
    ),
    version="0.2.0",
    lifespan=lifespan,
)

# ── CORS (allow SOC dashboard frontend) ───────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],           # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Prometheus instrumentation (optional — graceful if not installed) ─────────
try:
    from prometheus_fastapi_instrumentator import Instrumentator
    Instrumentator().instrument(app).expose(app)
    logger.info("Prometheus instrumentation enabled at /metrics.")
except ImportError:
    logger.info("prometheus-fastapi-instrumentator not installed — /metrics disabled.")


# ─────────────────────────────────────────────────────────────────────────────
# Health & Stats
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["ops"])
def health_check():
    """Readiness probe — checks Redis connectivity and loaded models."""
    global _redis_available
    checks = {
        "redis": _redis_available,
        "model_loaded": len(registry) > 0,
    }
    return {
        "status": "healthy" if _redis_available else "standalone",
        "checks": checks,
        "active_model": registry.active_name,
    }


@app.get("/stats", tags=["ops"])
def pipeline_stats():
    """Pipeline statistics — queue lengths, active model info."""
    stats = {
        "active_model": registry.active_name,
        "registered_models": registry.available,
        "flow_queue_length": 0,
        "redis_connected": _redis_available,
    }

    if _redis_available:
        try:
            stats["flow_queue_length"] = _get_redis().llen(FLOW_QUEUE_KEY)
        except Exception:
            pass

    return stats


# ─────────────────────────────────────────────────────────────────────────────
# Model Info
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/models", tags=["models"])
def list_models():
    """List all registered models."""
    models = []
    for name in registry.available:
        model = registry.get(name)
        models.append({
            "name": name,
            "class": model.__class__.__name__,
            "num_features": len(model.feature_columns),
            "num_classes": model.num_classes,
            "is_active": name == registry.active_name,
        })
    return {"models": models}


# ─────────────────────────────────────────────────────────────────────────────
# On-Demand Prediction
# ─────────────────────────────────────────────────────────────────────────────

def _run_and_record_inference(
    vector: FlowFeatureVector,
    data_source: str = "api_predict",
    ground_truth_label: Optional[str] = None,
) -> tuple[FlowPrediction, dict]:
    """Run active model inference, record telemetry, and broadcast via WebSocket/Redis."""
    try:
        model = registry.active
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    features = np.array(
        vector.to_feature_array(model.feature_columns),
        dtype=np.float64,
    ).reshape(1, -1)

    t0 = time.perf_counter()
    class_idx, confidence, class_probs = model.predict(features)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    predicted_class = CLASS_NAMES[class_idx]
    is_malicious = predicted_class != "Normal"

    prediction = FlowPrediction(
        flow_id=vector.flow_id,
        predicted_class=AttackClass(predicted_class),
        confidence=confidence,
        class_probabilities=class_probs,
        model_name=model.name,
        inference_latency_ms=latency_ms,
        shap_queued=is_malicious,
    )

    shap_result = None
    if is_malicious:
        shap_cand = compute_real_shap(model, vector)
        if shap_cand.get("available"):
            shap_result = shap_cand

    recorded = telemetry_store.record(
        vector=vector,
        prediction=prediction,
        data_source=data_source,
        ground_truth_label=ground_truth_label,
        shap_result=shap_result,
    )

    ws_payload = json.dumps({
        "type": "flow_event",
        "flow": recorded,
    })

    if _redis_available and is_malicious:
        try:
            alert_payload = {
                "flow_id": vector.flow_id,
                "src_ip": vector.src_ip,
                "dst_ip": vector.dst_ip,
                "predicted_class": predicted_class,
                "confidence": round(confidence, 4),
                "is_alert": is_malicious,
            }
            _get_redis().publish(ALERTS_CHANNEL, json.dumps(alert_payload))
        except Exception:
            pass

    if _app_loop is not None and _app_loop.is_running() and ws_manager.active_connections:
        try:
            asyncio.run_coroutine_threadsafe(ws_manager.broadcast(ws_payload), _app_loop)
        except Exception:
            pass

    return prediction, recorded


@app.post("/predict", tags=["inference"], response_model=dict)
def predict_flow(vector: FlowFeatureVector):
    """
    Run ML inference on a single FlowFeatureVector.

    Returns the FlowPrediction payload including class probabilities,
    confidence score, and model metadata.
    """
    prediction, _recorded = _run_and_record_inference(vector, data_source="api_predict")
    return json.loads(prediction.model_dump_json())


# ─────────────────────────────────────────────────────────────────────────────
# Dashboard & Analytics API Endpoints
# ─────────────────────────────────────────────────────────────────────────────

class ActiveModelRequest(BaseModel):
    model_name: str


class ReplayRequest(BaseModel):
    count: int = Field(default=25, ge=1, le=200)
    label_filter: str = Field(default="ALL")


class MonitorStartRequest(BaseModel):
    interval_sec: float = Field(default=1.2, ge=0.3, le=10.0)
    batch_size: int = Field(default=2, ge=1, le=10)


@app.get("/api/overview", tags=["dashboard"])
def dashboard_overview():
    """Real aggregated overview metrics, recent alerts, and recent flows."""
    return telemetry_store.get_overview(stream_manager.status())


@app.get("/api/flows", tags=["dashboard"])
def list_flows(
    predicted_class: Optional[str] = Query(default=None),
    protocol: Optional[str] = Query(default=None),
    only_malicious: bool = Query(default=False),
    search: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=250),
    offset: int = Query(default=0, ge=0),
):
    """Paginated, filterable list of processed network flows."""
    return telemetry_store.list_flows(
        predicted_class=predicted_class,
        protocol=protocol,
        only_malicious=only_malicious,
        search=search,
        limit=limit,
        offset=offset,
    )


@app.post("/api/flows/clear", tags=["dashboard"])
def clear_flows():
    """Clear the in-memory telemetry buffer (preserves models and evaluation data)."""
    telemetry_store.clear()
    return {"status": "cleared"}


@app.get("/api/alerts", tags=["dashboard"])
def list_alerts(
    severity: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    predicted_class: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=250),
    offset: int = Query(default=0, ge=0),
):
    """List recorded malicious flow alerts with filtering and severity rule metadata."""
    res = telemetry_store.list_flows(
        predicted_class=predicted_class,
        only_malicious=True,
        search=search,
        limit=1000,
        offset=0,
    )
    items = res["items"]
    if severity and severity != "ALL":
        items = [a for a in items if a["severity"] == severity]
    if status and status != "ALL":
        items = [a for a in items if a["alert_status"] == status]

    total = len(items)
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "severity_rule": SEVERITY_RULE_DOC,
        "items": items[offset : offset + limit],
    }


@app.post("/api/alerts/{flow_id}/acknowledge", tags=["dashboard"])
def acknowledge_alert(flow_id: str):
    """Record user acknowledgement of an alert in the backend store."""
    updated = telemetry_store.acknowledge_alert(flow_id, status="Acknowledged")
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Flow {flow_id} not found.")
    return updated


@app.get("/api/analytics", tags=["dashboard"])
def traffic_analytics():
    """Real traffic & attack analytics computed from processed flows."""
    return telemetry_store.get_analytics()


@app.get("/api/explain/{flow_id}", tags=["explainability"])
def explain_recorded_flow(
    flow_id: str,
    model_name: Optional[str] = Query(default=None),
):
    """
    Compute or return cached genuine SHAP explanation for a recorded flow.
    Never returns fabricated/DummySHAP values.
    """
    flow_rec = telemetry_store.get_flow(flow_id)
    vector = telemetry_store.get_vector(flow_id)
    if flow_rec is None or vector is None:
        raise HTTPException(status_code=404, detail=f"Flow {flow_id} not found in buffer.")

    target_model_name = model_name or registry.active_name
    try:
        model = registry.get(target_model_name)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))

    cached = telemetry_store.get_cached_shap(flow_id, model_name=model.name)
    if cached is not None:
        return {"flow": flow_rec, "shap": cached}

    shap_result = compute_real_shap(model, vector)
    if shap_result.get("available"):
        telemetry_store.set_cached_shap(flow_id, shap_result)

    return {"flow": flow_rec, "shap": shap_result}


@app.get("/api/models/evaluation", tags=["models"])
def model_evaluation(refresh: bool = Query(default=False)):
    """Real evaluation metrics of registered models against data/processed/test.parquet."""
    return telemetry_store.evaluate_models(force_refresh=refresh)


@app.post("/api/models/active", tags=["models"])
def switch_active_model(body: ActiveModelRequest):
    """Switch the active inference model in ModelRegistry."""
    try:
        registry.set_active(body.model_name)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {
        "active_model": registry.active_name,
        "available_models": registry.available,
    }


@app.get("/api/system/health", tags=["ops"])
def system_health():
    """Live subsystem probe for API, ML, SHAP, Redis, TimescaleDB, and Scapy."""
    return probe_system_health(
        redis_available=_redis_available,
        redis_url=REDIS_URL,
        ws_clients=len(ws_manager.active_connections),
    )


def _current_replay_source() -> str:
    stats_path = Path(__file__).resolve().parents[2] / "data" / "processed" / "preprocessing_stats.json"
    if stats_path.exists():
        try:
            meta = json.loads(stats_path.read_text(encoding="utf-8"))
            if not meta.get("is_synthetic", True):
                return "cicids2017_test_parquet"
        except Exception:
            pass
    return "synthetic_test_parquet"


@app.get("/api/sample-flow", tags=["inference"])
def get_sample_flow(label_filter: str = Query(default="ALL")):
    """Fetch one real row from data/processed/test.parquet formatted as FlowFeatureVector."""
    rows = telemetry_store.next_test_rows(count=1, label_filter=label_filter)
    if not rows:
        raise HTTPException(status_code=404, detail="No rows available in test.parquet.")
    vector, gt = row_to_flow_vector(rows[0])
    return {
        "data_source": _current_replay_source(),
        "ground_truth_label": gt,
        "vector": json.loads(vector.model_dump_json()),
    }


@app.post("/api/replay", tags=["monitoring"])
def replay_dataset(body: ReplayRequest):
    """
    Replay real rows from data/processed/test.parquet through the active ML model.
    """
    rows = telemetry_store.next_test_rows(count=body.count, label_filter=body.label_filter)
    if not rows:
        raise HTTPException(
            status_code=404,
            detail="No matching rows found in data/processed/test.parquet.",
        )

    src_tag = _current_replay_source()
    processed = []
    for row in rows:
        vector, gt = row_to_flow_vector(row)
        _pred, rec = _run_and_record_inference(
            vector,
            data_source=src_tag,
            ground_truth_label=gt,
        )
        processed.append(rec)

    return {
        "replayed_count": len(processed),
        "data_source": src_tag,
        "active_model": registry.active_name,
        "latest": processed[-1] if processed else None,
    }


async def _dataset_stream_loop():
    """Background task that streams rows from test.parquet through real ML inference."""
    try:
        src_tag = _current_replay_source()
        while stream_manager.running:
            rows = telemetry_store.next_test_rows(count=stream_manager.batch_size)
            for row in rows:
                vector, gt = row_to_flow_vector(row)
                _run_and_record_inference(
                    vector,
                    data_source=src_tag,
                    ground_truth_label=gt,
                )
            await asyncio.sleep(stream_manager.interval_sec)
    except asyncio.CancelledError:
        pass
    except Exception:
        logger.exception("Dataset stream loop crashed.")
        stream_manager.running = False
        stream_manager.mode = "idle"


@app.post("/api/monitor/start", tags=["monitoring"])
async def start_monitoring(body: MonitorStartRequest):
    """Start periodic dataset replay stream through real ML inference."""
    stream_manager.interval_sec = body.interval_sec
    stream_manager.batch_size = body.batch_size
    if not stream_manager.running:
        stream_manager.running = True
        stream_manager.mode = "dataset_replay"
        stream_manager.started_at = datetime.now(timezone.utc).isoformat()
        stream_manager._task = asyncio.create_task(_dataset_stream_loop())
    return stream_manager.status()


@app.post("/api/monitor/stop", tags=["monitoring"])
async def stop_monitoring():
    """Stop the active dataset replay stream."""
    stream_manager.running = False
    stream_manager.mode = "idle"
    if stream_manager._task is not None and not stream_manager._task.done():
        stream_manager._task.cancel()
        stream_manager._task = None
    return stream_manager.status()


# ─────────────────────────────────────────────────────────────────────────────
# WebSocket — Real-time Alert Stream
# ─────────────────────────────────────────────────────────────────────────────

class ConnectionManager:
    """Manages active WebSocket connections for alert broadcasting."""

    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info("WebSocket client connected. Total: %d", len(self.active_connections))

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        logger.info("WebSocket client disconnected. Total: %d", len(self.active_connections))

    async def broadcast(self, message: str):
        disconnected = []
        for connection in list(self.active_connections):
            try:
                await connection.send_text(message)
            except Exception:
                disconnected.append(connection)
        for conn in disconnected:
            if conn in self.active_connections:
                self.active_connections.remove(conn)


ws_manager = ConnectionManager()


@app.websocket("/ws/alerts")
async def websocket_alerts(websocket: WebSocket):
    """
    Real-time alert & flow stream.

    Forwards Redis ``alerts`` pub/sub messages when Redis is online, and
    also receives direct in-process broadcasts in standalone mode.
    """
    await ws_manager.connect(websocket)

    pubsub = None
    try:
        if _redis_available:
            r = _get_redis()
            pubsub = r.pubsub()
            pubsub.subscribe(ALERTS_CHANNEL)
        else:
            await websocket.send_text(json.dumps({
                "type": "status",
                "mode": "standalone",
                "message": "Connected to standalone in-process real-time stream (Redis offline)."
            }))

        while True:
            if pubsub is not None:
                message = pubsub.get_message(timeout=0.5)
                if message and message["type"] == "message":
                    await websocket.send_text(message["data"])
            else:
                await asyncio.sleep(0.5)

            try:
                data = await asyncio.wait_for(
                    websocket.receive_text(), timeout=0.1
                )
                if data == "ping":
                    await websocket.send_text("pong")
            except asyncio.TimeoutError:
                pass
            except WebSocketDisconnect:
                break

    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception("WebSocket error.")
    finally:
        ws_manager.disconnect(websocket)
        if pubsub is not None:
            try:
                pubsub.unsubscribe(ALERTS_CHANNEL)
                pubsub.close()
            except Exception:
                pass


# ─────────────────────────────────────────────────────────────────────────────
# Frontend SPA Serving (built React Vite bundle in frontend/dist)
# ─────────────────────────────────────────────────────────────────────────────

if (_FRONTEND_DIST / "assets").exists():
    app.mount(
        "/assets",
        StaticFiles(directory=str(_FRONTEND_DIST / "assets")),
        name="frontend-assets",
    )


@app.get("/", include_in_schema=False)
def serve_frontend():
    index_file = _FRONTEND_DIST / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {
        "service": "Enterprise NIDS — ML Inference API",
        "docs": "/docs",
        "note": "Frontend build not found at frontend/dist/index.html. Run 'npm run build' inside frontend/.",
    }
