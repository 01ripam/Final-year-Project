"""
train_pytorch.py
────────────────
Reproducible PyTorch 3-layer MLP training & evaluation script for ML-NIDS.

Standardizes the 76 canonical input features using a training-only fitted
StandardScaler, trains MLPNetwork (76 -> 128 -> 64 -> 7) with reproducible seeds,
class-weighted CrossEntropyLoss, AdamW + ReduceLROnPlateau, gradient clipping,
and deep-copied best-validation checkpointing, evaluates on the independent test
set, and persists weights (.pt), scaler (.pkl), and JSON metadata (.meta.json).

Run:
    python src/train/train_pytorch.py --class-weight balanced
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.metrics import classification_report, f1_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.utils.class_weight import compute_class_weight
except ImportError:
    torch = None

# Insert path to access project modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.data.label_mapper import CLASS_TO_INT, map_label
from src.models.base import CLASS_NAMES, NUM_CLASSES
from src.models.dummy import DEFAULT_FEATURE_COLUMNS
from src.models.pytorch import MLPNetwork
from src.train.train_lgbm import compute_comprehensive_metrics, load_data


def set_reproducible_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_and_evaluate(
    class_weight_mode: str = "balanced",
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 0.001,
    weight_decay: float = 1e-4,
    patience: int = 7,
    seed: int = 42,
    data_dir: str = "data/processed",
    models_dir: str = "models",
) -> Dict[str, Any]:
    if torch is None:
        raise ImportError("torch or scikit-learn not installed. Run: pip install torch scikit-learn")

    set_reproducible_seed(seed)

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

    print("Fitting StandardScaler on training split only...")
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scaler_path = out_dir / "scaler.pkl"
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    print(f"Scaler saved to {scaler_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    X_train_t = torch.tensor(X_train_s, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_val_t = torch.tensor(X_val_s, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.long)
    X_test_t = torch.tensor(X_test_s, dtype=torch.float32)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(
        TensorDataset(X_val_t, y_val_t),
        batch_size=batch_size,
        shuffle=False,
    )

    model = MLPNetwork(input_dim=len(DEFAULT_FEATURE_COLUMNS), num_classes=NUM_CLASSES).to(device)

    class_weights_list = None
    present = sorted(int(c) for c in np.unique(y_train))
    if class_weight_mode == "balanced":
        weights_arr = np.zeros(NUM_CLASSES, dtype=np.float32)
        computed = compute_class_weight(class_weight="balanced", classes=np.array(present), y=y_train)
        for cls_idx, w in zip(present, computed):
            weights_arr[int(cls_idx)] = float(w)
        class_weights_list = [round(float(w), 6) for w in weights_arr]
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights_arr, dtype=torch.float32, device=device))
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_val_loss = float("inf")
    best_epoch = 0
    best_model_state = copy.deepcopy(model.state_dict())
    patience_counter = 0
    history = []

    print(f"Training PyTorch MLP (class_weight={class_weight_mode}, seed={seed})...")
    t_train0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * batch_X.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        val_preds_list = []
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item() * batch_X.size(0)
                val_preds_list.append(torch.argmax(outputs, dim=1).cpu().numpy())

        val_loss /= len(val_loader.dataset)
        val_preds = np.concatenate(val_preds_list)
        val_f1_macro = float(f1_score(y_val, val_preds, labels=present, average="macro", zero_division=0))
        scheduler.step(val_loss)

        history.append({
            "epoch": epoch,
            "train_loss": round(float(train_loss), 6),
            "val_loss": round(float(val_loss), 6),
            "val_f1_macro": round(val_f1_macro, 6),
            "lr": float(optimizer.param_groups[0]["lr"]),
        })
        print(f"Epoch {epoch:02d}/{epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f} - Val Macro-F1: {val_f1_macro:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}).")
                break

    train_time_s = time.perf_counter() - t_train0

    print("Evaluating best checkpoint on independent test set...")
    model.load_state_dict(best_model_state)
    model.eval()

    t_inf0 = time.perf_counter()
    with torch.no_grad():
        logits = model(X_test_t.to(device))
        proba_test = torch.softmax(logits, dim=1).cpu().numpy().astype(np.float64)
    inf_time_ms = (time.perf_counter() - t_inf0) * 1000.0

    metrics = compute_comprehensive_metrics(y_test, proba_test, inf_time_ms)
    y_pred = np.argmax(proba_test, axis=1)

    print(f"\n[PyTorch MLP] Train Time: {train_time_s:.3f}s | Best Epoch: {best_epoch} | Best Val Loss: {best_val_loss:.5f}")
    print(f"Test Accuracy: {metrics['accuracy']:.5f} | Macro-F1: {metrics['f1_macro']:.5f} | Weighted-F1: {metrics['f1_weighted']:.5f} | OvR ROC-AUC: {metrics['roc_auc_ovr_macro']}")
    print(f"Malicious Recall: {metrics['malicious_detection_recall']:.5f} | Normal FPR: {metrics['false_positive_rate_normal']:.5f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, labels=list(range(NUM_CLASSES)), target_names=CLASS_NAMES, zero_division=0))
    print("Confusion Matrix (rows=true, cols=pred):")
    print(np.array(metrics["confusion_matrix"]))

    model_out_path = out_dir / "pytorch-mlp-v1.pt"
    torch.save(best_model_state, model_out_path)

    total_params = sum(p.numel() for p in model.parameters())
    meta = {
        "model_id": "pytorch-mlp-v1.0",
        "version": "1.0.0",
        "framework": "pytorch",
        "artifact_path": str(model_out_path),
        "scaler_path": str(scaler_path),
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
            "supported_classes": [CLASS_NAMES[i] for i in present],
            "unsupported_classes": [CLASS_NAMES[i] for i in range(NUM_CLASSES) if i not in present],
        },
        "architecture": {
            "class": "MLPNetwork",
            "input_dim": len(DEFAULT_FEATURE_COLUMNS),
            "hidden_layers": [128, 64],
            "activations": ["ReLU", "ReLU"],
            "dropout": 0.2,
            "output_dim": NUM_CLASSES,
            "total_trainable_parameters": int(total_params),
        },
        "num_features": len(DEFAULT_FEATURE_COLUMNS),
        "feature_columns": list(DEFAULT_FEATURE_COLUMNS),
        "class_mapping": CLASS_TO_INT,
        "preprocessing": {
            "scaler": "StandardScaler(with_mean=True, with_std=True)",
            "fitted_on": "train_only",
            "n_samples_seen": int(scaler.n_samples_seen_),
            "imputation": preproc_meta.get("imputation_fitted_on", "train_only"),
        },
        "hyperparameters": {
            "optimizer": "AdamW",
            "lr": lr,
            "weight_decay": weight_decay,
            "scheduler": "ReduceLROnPlateau(factor=0.5, patience=3)",
            "loss": "CrossEntropyLoss",
            "class_weight_mode": class_weight_mode,
            "class_weights": class_weights_list,
            "batch_size": batch_size,
            "max_epochs": epochs,
            "early_stopping_patience": patience,
            "grad_clip_norm": 1.0,
            "random_seed": seed,
        },
        "training_summary": {
            "training_time_s": round(train_time_s, 4),
            "epochs_completed": len(history),
            "best_epoch": best_epoch,
            "best_val_loss": round(float(best_val_loss), 6),
            "device": str(device),
            "history": history,
        },
        "evaluation_test": metrics,
    }
    meta_path = out_dir / "pytorch-mlp-v1.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved model → {model_out_path}")
    print(f"Saved metadata → {meta_path}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PyTorch MLP NIDS classifier.")
    parser.add_argument("--class-weight", choices=["balanced", "none"], default="balanced")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--models-dir", type=str, default="models")
    args = parser.parse_args()
    train_and_evaluate(
        class_weight_mode=args.class_weight,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        seed=args.seed,
        data_dir=args.data_dir,
        models_dir=args.models_dir,
    )


if __name__ == "__main__":
    main()
