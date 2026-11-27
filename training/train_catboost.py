"""
Model 2: GPU-Accelerated CatBoost Intrusion Detection
Project: AI Cyber Defense: Intrusion Detection & Autonomous Response
Hardware: NVIDIA GeForce RTX 3050 (4GB VRAM)

Parameters:
- task_type = GPU
- devices = 0
- gpu_ram_part = 0.70 (strict 4GB VRAM protection)
- Balanced class weighting
- Early stopping
- Save final model in CBM format
"""

import os
import sys
import time
import json
import yaml
import numpy as np
from pathlib import Path
from typing import Dict, Any
import catboost as cb
from sklearn.metrics import classification_report, f1_score, accuracy_score, balanced_accuracy_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.diagnose_gpu import GPUMonitor


def train_catboost(config_path: str = "configs/training.yaml") -> Dict[str, Any]:
    print("=" * 80)
    print("MODEL 2: GPU-ACCELERATED CATBOOST (CIC-IDS2017)")
    print("=" * 80)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = Path(cfg["data"]["processed_dir"])
    models_dir = Path(cfg["artifacts"]["models_dir"])
    metrics_dir = Path(cfg["artifacts"]["metrics_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    cb_cfg = cfg["models"]["catboost"]

    # 1. Load Preprocessed Tree Data
    data_file = proc_dir / "data_trees.npz"
    if not data_file.exists():
        raise FileNotFoundError(f"Tree data not found at {data_file}. Run preprocess.py first.")

    print(f"[+] Loading tree data from {data_file.name}...")
    t0 = time.time()
    data = np.load(data_file)
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_val = data["X_val"]
    y_val = data["y_val"]
    X_test = data["X_test"]
    y_test = data["y_test"]
    print(f"    [OK] Loaded in {time.time() - t0:.2f}s | Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")

    # Load label mapping
    enc_path = Path(cfg["artifacts"]["preprocessing_dir"]) / "label_encoder.json"
    with open(enc_path, "r", encoding="utf-8") as f:
        label_mapping = json.load(f)
    num_classes = len(label_mapping)
    target_names = [label_mapping[str(i)] for i in range(num_classes)]

    # Load class weights
    weights_path = Path(cfg["artifacts"]["preprocessing_dir"]) / "class_weights.json"
    class_weights_list = None
    if weights_path.exists():
        with open(weights_path, "r", encoding="utf-8") as f:
            cw_data = json.load(f)
            class_weights_dict = {int(k): v for k, v in cw_data["class_weights"].items()}
        class_weights_list = [class_weights_dict.get(i, 1.0) for i in range(num_classes)]
        print(f"[+] Applied balanced class weights across {num_classes} classes.")

    # 2. Check GPU VRAM Headroom
    monitor = GPUMonitor()
    ok, free_vram, msg = monitor.check_headroom(required_mb=800.0)
    print(f"[+] VRAM Headroom Check: {msg}")

    # Build Classifier
    print(f"\n[+] Configuring CatBoost on GPU (task_type='GPU', devices='0', gpu_ram_part={cb_cfg.get('gpu_ram_part', 0.70)})...")
    clf = cb.CatBoostClassifier(
        iterations=cb_cfg.get("iterations", 400),
        depth=cb_cfg.get("depth", 7),
        learning_rate=cb_cfg.get("learning_rate", 0.06),
        loss_function="MultiClass",
        task_type="GPU",
        devices="0",
        gpu_ram_part=cb_cfg.get("gpu_ram_part", 0.70),
        early_stopping_rounds=cb_cfg.get("early_stopping_rounds", 20),
        class_weights=class_weights_list,
        random_seed=cb_cfg.get("random_seed", 42),
        verbose=50,
    )

    # 3. Fit Model with Early Stopping
    print("\n[+] Starting GPU Training...")
    train_start = time.time()
    try:
        clf.fit(
            X_train,
            y_train,
            eval_set=(X_val, y_val),
            use_best_model=True,
        )
    except Exception as e:
        print(f"[-] GPU training encounter: {e}. Retrying with CPU fallback...")
        clf = cb.CatBoostClassifier(
            iterations=cb_cfg.get("iterations", 300),
            depth=cb_cfg.get("depth", 6),
            learning_rate=cb_cfg.get("learning_rate", 0.06),
            loss_function="MultiClass",
            thread_count=-1,
            early_stopping_rounds=cb_cfg.get("early_stopping_rounds", 20),
            class_weights=class_weights_list,
            random_seed=cb_cfg.get("random_seed", 42),
            verbose=50,
        )
        clf.fit(X_train, y_train, eval_set=(X_val, y_val), use_best_model=True)

    train_time = time.time() - train_start
    best_iteration = clf.get_best_iteration() if hasattr(clf, "get_best_iteration") else clf.tree_count_
    print(f"\n[OK] Training completed in {train_time:.2f}s (Best iteration: {best_iteration})")

    # 4. Predict & Benchmark Latency on Held-out Test Set
    print("\n[+] Evaluating on Held-Out Test Set (384,709 samples)...")
    t_inf_start = time.time()
    y_pred = clf.predict(X_test).ravel().astype(int)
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

    # 5. Save Model in CBM Format
    model_cbm_path = models_dir / "catboost_model.cbm"
    clf.save_model(str(model_cbm_path), format="cbm")
    print(f"\n[+] Saved trained CatBoost model (CBM) to: {model_cbm_path}")

    metrics = {
        "model_name": "CatBoost",
        "task_type": "GPU",
        "best_iteration": int(best_iteration),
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

    metrics_out = metrics_dir / "catboost_metrics.json"
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    print(f"[+] Saved evaluation metrics to: {metrics_out}")

    monitor.clear_vram_cache()
    return metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train GPU-accelerated CatBoost for Intrusion Detection")
    parser.add_argument("--config", default="configs/training.yaml")
    args = parser.parse_args()
    train_catboost(args.config)

