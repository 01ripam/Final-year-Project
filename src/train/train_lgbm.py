"""
train_lgbm.py
─────────────
Reproducible LightGBM multiclass training & evaluation script for ML-NIDS.

Loads train.parquet, val.parquet, and test.parquet produced by
src/data/data_loader.py, verifies canonical 76-feature alignment, trains an
LGBMClassifier with validation early stopping and configurable class weighting,
evaluates on the independent test set (including confusion matrix, per-class
FPR/FNR, macro/weighted F1, and OvR ROC-AUC), and persists both the model
pickle and a complete JSON metadata/versioning sidecar.

Run:
    python src/train/train_lgbm.py --class-weight balanced
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
        precision_score,
        recall_score,
        roc_auc_score,
    )
except ImportError:
    lgb = None

# Insert path to access project modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.data.label_mapper import CLASS_TO_INT, map_label
from src.models.base import CLASS_NAMES, NUM_CLASSES
from src.models.dummy import DEFAULT_FEATURE_COLUMNS


def load_data(filepath: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load Parquet split using canonical feature ordering and unified integer labels."""
    df = pd.read_parquet(filepath)
    missing_feats = [c for c in DEFAULT_FEATURE_COLUMNS if c not in df.columns]
    if missing_feats:
        raise KeyError(f"{filepath} missing {len(missing_feats)} canonical features: {missing_feats[:5]}")

    X = df[DEFAULT_FEATURE_COLUMNS].values.astype(np.float64)
    if "label_int" in df.columns:
        y = df["label_int"].values.astype(np.int64)
    elif "unified_label" in df.columns:
        y = np.array([CLASS_TO_INT[lbl] for lbl in df["unified_label"].values], dtype=np.int64)
    elif "label" in df.columns:
        y = np.array([CLASS_TO_INT[map_label(str(lbl), strict=False)] for lbl in df["label"].values], dtype=np.int64)
    else:
        raise KeyError(f"{filepath} contains neither 'label_int', 'unified_label', nor 'label'.")
    return X, y


def compute_comprehensive_metrics(
    y_true: np.ndarray,
    proba: np.ndarray,
    inference_ms: float,
) -> Dict[str, Any]:
    """Compute complete multiclass evaluation metrics, confusion matrix, and per-class FPR/FNR."""
    y_pred = np.argmax(proba, axis=1)
    labels = list(range(NUM_CLASSES))
    present_ids = sorted(int(c) for c in np.unique(y_true))

    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, labels=present_ids, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, labels=present_ids, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, labels=present_ids, average="macro", zero_division=0))
    prec_weighted = float(precision_score(y_true, y_pred, labels=present_ids, average="weighted", zero_division=0))
    rec_weighted = float(recall_score(y_true, y_pred, labels=present_ids, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, labels=present_ids, average="weighted", zero_division=0))

    # Full 7-class macro F1 (includes 0.0 for unrepresented classes if any)
    f1_macro_all7 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))

    try:
        if len(present_ids) == 2:
            pos_id = present_ids[1]
            # Normalize probability slice over present classes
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

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    total = int(cm.sum())
    p_cls, r_cls, f1_cls, supp_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    per_class = []
    for idx, cname in enumerate(CLASS_NAMES):
        tp = int(cm[idx, idx])
        fn = int(cm[idx, :].sum() - tp)
        fp = int(cm[:, idx].sum() - tp)
        tn = int(total - tp - fn - fp)
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
        per_class.append({
            "class_id": idx,
            "class_name": cname,
            "precision": round(float(p_cls[idx]), 6),
            "recall": round(float(r_cls[idx]), 6),
            "f1_score": round(float(f1_cls[idx]), 6),
            "fpr": round(fpr, 6),
            "fnr": round(fnr, 6),
            "support": int(supp_cls[idx]),
            "predicted_count": int(cm[:, idx].sum()),
        })

    # Binary malicious-vs-normal summary (class 0 = Normal, classes 1..6 = Malicious)
    y_true_mal = (y_true != 0).astype(int)
    y_pred_mal = (y_pred != 0).astype(int)
    mal_tp = int(((y_true_mal == 1) & (y_pred_mal == 1)).sum())
    mal_fn = int(((y_true_mal == 1) & (y_pred_mal == 0)).sum())
    mal_fp = int(((y_true_mal == 0) & (y_pred_mal == 1)).sum())
    mal_tn = int(((y_true_mal == 0) & (y_pred_mal == 0)).sum())
    mal_recall = float(mal_tp / (mal_tp + mal_fn)) if (mal_tp + mal_fn) > 0 else 0.0
    normal_fpr = float(mal_fp / (mal_fp + mal_tn)) if (mal_fp + mal_tn) > 0 else 0.0

    return {
        "accuracy": round(acc, 6),
        "precision_macro": round(prec_macro, 6),
        "recall_macro": round(rec_macro, 6),
        "f1_macro": round(f1_macro, 6),
        "f1_macro_all_7_classes": round(f1_macro_all7, 6),
        "precision_weighted": round(prec_weighted, 6),
        "recall_weighted": round(rec_weighted, 6),
        "f1_weighted": round(f1_weighted, 6),
        "roc_auc_ovr_macro": round(roc_auc, 6) if roc_auc is not None else None,
        "supported_class_ids": present_ids,
        "supported_classes": [CLASS_NAMES[i] for i in present_ids],
        "malicious_detection_recall": round(mal_recall, 6),
        "false_positive_rate_normal": round(normal_fpr, 6),
        "inference_time_ms": round(inference_ms, 3),
        "avg_inference_ms_per_flow": round(inference_ms / max(len(y_true), 1), 6),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def train_and_evaluate(class_weight_mode: str = "balanced", data_dir: str = "data/processed", models_dir: str = "models") -> Dict[str, Any]:
    if lgb is None:
        raise ImportError("lightgbm or scikit-learn not installed. Run: pip install lightgbm scikit-learn")

    data_path = Path(data_dir)
    train_path = data_path / "train.parquet"
    val_path = data_path / "val.parquet"
    test_path = data_path / "test.parquet"

    if not all(p.exists() for p in [train_path, val_path, test_path]):
        raise FileNotFoundError("Processed parquet splits not found. Run src/data/data_loader.py first.")

    preproc_meta = {}
    preproc_path = data_path / "preprocessing_stats.json"
    if preproc_path.exists():
        preproc_meta = json.loads(preproc_path.read_text(encoding="utf-8"))

    print("Loading datasets...")
    X_train, y_train = load_data(train_path)
    X_val, y_val = load_data(val_path)
    X_test, y_test = load_data(test_path)
    print(f"Train shape: {X_train.shape}, Val shape: {X_val.shape}, Test shape: {X_test.shape}")

    present_train_classes = sorted(int(c) for c in np.unique(y_train))
    cw_arg = "balanced" if class_weight_mode == "balanced" else None
    hyperparams = {
        "objective": "multiclass",
        "num_class": len(present_train_classes),
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 7,
        "num_leaves": 63,
        "min_child_samples": 20,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
        "class_weight": cw_arg,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }

    print(f"Training LightGBM Classifier (num_class={len(present_train_classes)}, supported={[CLASS_NAMES[i] for i in present_train_classes]}, class_weight={cw_arg})...")
    model = lgb.LGBMClassifier(**hyperparams)

    t_train0 = time.perf_counter()
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=True)],
    )
    train_time_s = time.perf_counter() - t_train0

    print("Evaluating on independent test set...")
    t_inf0 = time.perf_counter()
    raw_proba = np.asarray(model.predict_proba(X_test), dtype=np.float64)
    proba_test = np.zeros((raw_proba.shape[0], NUM_CLASSES), dtype=np.float64)
    for col_i, cls_id in enumerate(model.classes_):
        proba_test[:, int(cls_id)] = raw_proba[:, col_i]
    inf_time_ms = (time.perf_counter() - t_inf0) * 1000.0

    metrics = compute_comprehensive_metrics(y_test, proba_test, inf_time_ms)
    y_pred = np.argmax(proba_test, axis=1)

    print(f"\n[LightGBM] Train Time: {train_time_s:.3f}s | Best Iter: {model.best_iteration_} | Trees: {model.booster_.num_trees()}")
    print(f"Test Accuracy: {metrics['accuracy']:.5f} | Macro-F1: {metrics['f1_macro']:.5f} | Weighted-F1: {metrics['f1_weighted']:.5f} | OvR ROC-AUC: {metrics['roc_auc_ovr_macro']}")
    print(f"Malicious Recall: {metrics['malicious_detection_recall']:.5f} | Normal FPR: {metrics['false_positive_rate_normal']:.5f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, labels=list(range(NUM_CLASSES)), target_names=CLASS_NAMES, zero_division=0))
    print("Confusion Matrix (rows=true, cols=pred):")
    print(np.array(metrics["confusion_matrix"]))

    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_out_path = out_dir / "lgbm-v1.pkl"
    with open(model_out_path, "wb") as f:
        pickle.dump(model, f)

    meta = {
        "model_id": "lightgbm-v1.0",
        "version": "1.0.0",
        "framework": "lightgbm",
        "artifact_path": str(model_out_path),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "train_path": str(train_path),
            "val_path": str(val_path),
            "test_path": str(test_path),
            "is_synthetic": preproc_meta.get("is_synthetic", True),
            "input_files": preproc_meta.get("input_files", ["data/raw/synthetic_cicids.csv"]),
            "split_strategy": preproc_meta.get("split_strategy", "unknown"),
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
            "test_rows": int(len(X_test)),
            "supported_classes": [CLASS_NAMES[i] for i in present_train_classes],
            "unsupported_classes": [CLASS_NAMES[i] for i in range(NUM_CLASSES) if i not in present_train_classes],
        },
        "num_features": len(DEFAULT_FEATURE_COLUMNS),
        "feature_columns": list(DEFAULT_FEATURE_COLUMNS),
        "class_mapping": CLASS_TO_INT,
        "preprocessing": {
            "scaling": "none (raw float64 flow features)",
            "imputation": preproc_meta.get("imputation_fitted_on", "train_only"),
        },
        "hyperparameters": hyperparams,
        "training_summary": {
            "training_time_s": round(train_time_s, 4),
            "best_iteration": int(model.best_iteration_),
            "fitted_trees": int(model.booster_.num_trees()),
            "early_stopping_rounds": 20,
            "best_val_multi_logloss": float(
                list(model.best_score_.get("valid_0", {}).values())[0]
            ) if model.best_score_ else None,
        },
        "evaluation_test": metrics,
    }
    meta_path = out_dir / "lgbm-v1.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved model → {model_out_path}")
    print(f"Saved metadata → {meta_path}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LightGBM NIDS classifier.")
    parser.add_argument("--class-weight", choices=["balanced", "none"], default="balanced")
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--models-dir", type=str, default="models")
    args = parser.parse_args()
    train_and_evaluate(args.class_weight, args.data_dir, args.models_dir)


if __name__ == "__main__":
    main()
