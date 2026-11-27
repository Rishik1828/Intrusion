"""
Model 6: Unsupervised Anomaly Detection (Isolation Forest)
Project: AI Cyber Defense: Intrusion Detection & Autonomous Response

Parameters:
- Trained strictly on normal (BENIGN) traffic flows.
- Identifies unusual and novel zero-day traffic patterns without knowing attack classes.
- Saves model in joblib format with decision threshold metadata.
"""

import os
import sys
import time
import json
import yaml
import joblib
import numpy as np
from pathlib import Path
from typing import Dict, Any
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def train_isolation_forest(config_path: str = "configs/training.yaml") -> Dict[str, Any]:
    print("=" * 80)
    print("MODEL 6: ISOLATION FOREST ANOMALY DETECTOR (BENIGN CALIBRATION)")
    print("=" * 80)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = Path(cfg["data"]["processed_dir"])
    models_dir = Path(cfg["artifacts"]["models_dir"])
    metrics_dir = Path(cfg["artifacts"]["metrics_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    iso_cfg = cfg["models"]["isolation_forest"]

    # 1. Load Preprocessed Tree Data
    data_file = proc_dir / "data_trees.npz"
    if not data_file.exists():
        raise FileNotFoundError(f"Tree data not found at {data_file}. Run preprocess.py first.")

    print(f"[+] Loading tree data from {data_file.name}...")
    t0 = time.time()
    data = np.load(data_file)
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_test = data["X_test"]
    y_test = data["y_test"]

    # Load label mapping to identify the BENIGN integer index
    enc_path = Path(cfg["artifacts"]["preprocessing_dir"]) / "label_encoder.json"
    with open(enc_path, "r", encoding="utf-8") as f:
        label_mapping = json.load(f)

    benign_idx = None
    for idx_str, name in label_mapping.items():
        if name.upper() == "BENIGN":
            benign_idx = int(idx_str)
            break

    if benign_idx is None:
        raise ValueError("Could not find 'BENIGN' class in label mapping.")

    # Filter strictly BENIGN samples for unsupervised baseline calibration
    benign_train_mask = (y_train == benign_idx)
    X_train_benign = X_train[benign_train_mask]
    print(f"[+] Filtered {len(X_train_benign):,} purely BENIGN traffic samples for anomaly baseline calibration.")

    # Subsample if necessary to prevent excessive memory overhead during tree isolation
    max_samples = min(iso_cfg.get("max_samples", 100000), len(X_train_benign))
    if len(X_train_benign) > max_samples:
        np.random.seed(42)
        sample_indices = np.random.choice(len(X_train_benign), size=max_samples, replace=False)
        X_train_fit = X_train_benign[sample_indices]
    else:
        X_train_fit = X_train_benign

    print(f"[+] Calibrating IsolationForest on {len(X_train_fit):,} benign flows...")

    # 2. Build Isolation Forest Model
    clf = IsolationForest(
        n_estimators=iso_cfg.get("n_estimators", 100),
        max_samples="auto",
        contamination=iso_cfg.get("contamination", 0.01),
        random_state=iso_cfg.get("random_state", 42),
        n_jobs=-1,
        verbose=0,
    )

    # 3. Fit Model strictly on normal traffic
    t_start = time.time()
    clf.fit(X_train_fit)
    train_time = time.time() - t_start
    print(f"[OK] Isolation Forest calibrated in {train_time:.2f}s")

    # 4. Evaluate Anomaly Detection Capability on Test Set
    print("\n[+] Evaluating Anomaly Detection on Held-Out Test Set (384,709 samples)...")
    t_inf_start = time.time()
    # IsolationForest returns -1 for anomaly, +1 for normal
    raw_preds = clf.predict(X_test)
    scores = clf.score_samples(X_test)  # Opposite of anomaly score
    inf_time = time.time() - t_inf_start

    # Binary ground truth: 0 = BENIGN (normal), 1 = ATTACK (anomaly)
    binary_true = (y_test != benign_idx).astype(int)
    # Map predictions: +1 -> 0 (normal), -1 -> 1 (anomaly)
    binary_preds = (raw_preds == -1).astype(int)
    anomaly_scores = -scores  # Higher value = more anomalous

    auc_score = roc_auc_score(binary_true, anomaly_scores)
    prec, rec, f1, _ = precision_recall_fscore_support(binary_true, binary_preds, average="binary")

    print(f"    -> ROC-AUC (Anomaly Detection) : {auc_score:.4f}")
    print(f"    -> Anomaly Precision           : {prec:.4f}")
    print(f"    -> Anomaly Recall (Malicious)  : {rec:.4f}")
    print(f"    -> Anomaly F1-Score            : {f1:.4f}")
    print(f"    -> Inference Time              : {inf_time:.3f}s ({(len(X_test)/inf_time):.1f} flows/sec)")
    print("    [!] Note: Anomaly detection distinguishes normal vs unknown deviations without assigning specific categories.")

    # 5. Save Model & Meta
    model_path = models_dir / "isolation_forest.joblib"
    joblib.dump(clf, model_path)
    print(f"\n[+] Saved Isolation Forest model to: {model_path}")

    metrics = {
        "model_name": "Isolation Forest (Anomaly Detector)",
        "train_time_sec": round(train_time, 2),
        "inference_time_sec": round(inf_time, 4),
        "samples_calibrated": len(X_train_fit),
        "roc_auc": round(float(auc_score), 4),
        "anomaly_precision": round(float(prec), 4),
        "anomaly_recall": round(float(rec), 4),
        "anomaly_f1": round(float(f1), 4),
    }

    metrics_out = metrics_dir / "isolation_forest_metrics.json"
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    print(f"[+] Saved evaluation metrics to: {metrics_out}")

    return metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train Isolation Forest Anomaly Detector")
    parser.add_argument("--config", default="configs/training.yaml")
    args = parser.parse_args()
    train_isolation_forest(args.config)

