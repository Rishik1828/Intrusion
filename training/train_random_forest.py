"""
Model 5: Multi-Core CPU Baseline Random Forest
Project: AI Cyber Defense: Intrusion Detection & Autonomous Response
Hardware: Intel i5-12500H (12 cores, 16 threads)

Parameters:
- Scikit-learn RandomForestClassifier
- n_estimators, max_depth, min_samples_split, min_samples_leaf, max_features
- class_weight = 'balanced'
- Model artifact saved in Joblib format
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, accuracy_score, balanced_accuracy_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def train_random_forest(config_path: str = "configs/training.yaml") -> Dict[str, Any]:
    print("=" * 80)
    print("MODEL 5: RANDOM FOREST CPU BASELINE (CIC-IDS2017)")
    print("=" * 80)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = Path(cfg["data"]["processed_dir"])
    models_dir = Path(cfg["artifacts"]["models_dir"])
    metrics_dir = Path(cfg["artifacts"]["metrics_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    rf_cfg = cfg["models"]["random_forest"]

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
    print(f"    [OK] Loaded in {time.time() - t0:.2f}s | Train: {X_train.shape} | Test: {X_test.shape}")

    # Load label mapping
    enc_path = Path(cfg["artifacts"]["preprocessing_dir"]) / "label_encoder.json"
    with open(enc_path, "r", encoding="utf-8") as f:
        label_mapping = json.load(f)
    num_classes = len(label_mapping)
    target_names = [label_mapping[str(i)] for i in range(num_classes)]

    # 2. Build Random Forest Classifier
    # Note: On 1.8M samples, training 100 deep trees on CPU can take a few minutes.
    print(f"\n[+] Configuring RandomForestClassifier across CPU threads...")
    clf = RandomForestClassifier(
        n_estimators=rf_cfg.get("n_estimators", 100),
        max_depth=rf_cfg.get("max_depth", 20),
        min_samples_split=rf_cfg.get("min_samples_split", 5),
        min_samples_leaf=rf_cfg.get("min_samples_leaf", 2),
        max_features=rf_cfg.get("max_features", "sqrt"),
        class_weight=rf_cfg.get("class_weight", "balanced"),
        n_jobs=-1,
        random_state=rf_cfg.get("random_state", 42),
        verbose=1,
    )

    # 3. Fit Model
    print("\n[+] Training Random Forest...")
    train_start = time.time()
    clf.fit(X_train, y_train)
    train_time = time.time() - train_start
    print(f"\n[OK] Random Forest training completed in {train_time:.2f}s")

    # 4. Predict & Benchmark Latency on Held-out Test Set
    print("\n[+] Evaluating on Held-Out Test Set (384,709 samples)...")
    t_inf_start = time.time()
    y_pred = clf.predict(X_test)
    inf_time = time.time() - t_inf_start
    throughput = len(X_test) / inf_time
    latency_ms_per_sample = (inf_time / len(X_test)) * 1000.0

    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print(f"    -> Accuracy         : {acc * 100:.2f}%")
    print(f"    -> Balanced Accuracy: {bal_acc * 100:.2f}%")
    print(f"    -> Macro F1-Score   : {macro_f1:.4f}")
    print(f"    -> Weighted F1-Score: {weighted_f1:.4f}")
    print(f"    -> Inference Time   : {inf_time:.3f}s ({throughput:.1f} flows/sec | {latency_ms_per_sample:.4f} ms/flow)")

    clf_report = classification_report(
        y_test,
        y_pred,
        target_names=target_names,
        output_dict=True,
        zero_division=0
    )

    # 5. Save Model
    model_path = models_dir / "random_forest_model.joblib"
    joblib.dump(clf, model_path)
    print(f"\n[+] Saved Random Forest model to: {model_path}")

    metrics = {
        "model_name": "Random Forest",
        "device": "cpu",
        "train_time_sec": round(train_time, 2),
        "inference_time_sec": round(inf_time, 4),
        "throughput_samples_per_sec": round(throughput, 1),
        "latency_ms_per_sample": round(latency_ms_per_sample, 4),
        "accuracy": round(float(acc), 4),
        "balanced_accuracy": round(float(bal_acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "classification_report": clf_report,
    }

    metrics_out = metrics_dir / "random_forest_metrics.json"
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    print(f"[+] Saved evaluation metrics to: {metrics_out}")

    return metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train Random Forest CPU Baseline")
    parser.add_argument("--config", default="configs/training.yaml")
    args = parser.parse_args()
    train_random_forest(args.config)

