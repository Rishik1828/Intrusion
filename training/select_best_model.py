"""
Phase 9: Champion Model Selection & Production Deployment Package
Project: AI Cyber Defense: Intrusion Detection & Autonomous Response

This module:
1. Selects the champion model based on multi-objective validation ranking.
2. Supports administrator override via CLI (`--override <model_name>`).
3. Packages the production artifacts into `artifacts/models/production_model/`:
   - production_model (JSON / txt / pt / joblib)
   - production_manifest.json (version, architecture, timestamp, training parameters)
   - label_encoder.json
   - feature_names.json
   - imputation_medians.json
   - scaler.joblib (if applicable)
"""

import os
import sys
import shutil
import json
import yaml
import time
import argparse
from pathlib import Path
from typing import Dict, Any

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.compare_models import compare_all_models


def select_and_package_model(
    config_path: str = "configs/training.yaml",
    admin_override: str = None
) -> Dict[str, Any]:
    print("=" * 80)
    print("PHASE 9: CHAMPION MODEL PACKAGING & DEPLOYMENT PREPARATION")
    print("=" * 80)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    models_dir = Path(cfg["artifacts"]["models_dir"])
    metrics_dir = Path(cfg["artifacts"]["metrics_dir"])
    prep_dir = Path(cfg["artifacts"]["preprocessing_dir"])
    prod_dir = models_dir / "production_model"
    prod_dir.mkdir(parents=True, exist_ok=True)

    # 1. Determine Selected Model
    comparison = compare_all_models(config_path)
    if not comparison:
        raise RuntimeError("No trained model evaluations found to compare.")

    selected_model = admin_override if admin_override else comparison["top_model"]
    if admin_override:
        print(f"\n[!] ADMINISTRATOR OVERRIDE ACTIVE: Manually selected '{selected_model}'")
    else:
        print(f"\n[+] AUTOMATIC SELECTION: '{selected_model}' based on top composite validation ranking.")

    # 2. Identify Model Files
    file_map = {
        "XGBoost": ("xgboost_model.json", models_dir / "xgboost_model.json", metrics_dir / "xgboost_metrics.json"),
        "LightGBM": ("lightgbm_model.txt", models_dir / "lightgbm_model.txt", metrics_dir / "lightgbm_metrics.json"),
        "CatBoost": ("catboost_model.cbm", models_dir / "catboost_model.cbm", metrics_dir / "catboost_metrics.json"),
        "Deep Neural Network": ("dnn_model.pt", models_dir / "dnn_model.pt", metrics_dir / "dnn_metrics.json"),
        "Random Forest": ("random_forest_model.joblib", models_dir / "random_forest_model.joblib", metrics_dir / "random_forest_metrics.json"),
    }

    if selected_model not in file_map:
        raise ValueError(f"Unrecognized model '{selected_model}'. Available options: {list(file_map.keys())}")

    target_filename, source_model_path, source_metric_path = file_map[selected_model]
    if not source_model_path.exists():
        raise FileNotFoundError(f"Model file not found at {source_model_path}")

    # Copy Model File to production directory
    dest_model_path = prod_dir / target_filename
    shutil.copy2(source_model_path, dest_model_path)
    print(f"[+] Packaged model artifact: {dest_model_path.name}")

    # Copy Preprocessing Artifacts
    for p_file in ["label_encoder.json", "feature_names.json", "imputation_medians.json", "scaler.joblib"]:
        src = prep_dir / p_file
        if src.exists():
            shutil.copy2(src, prod_dir / p_file)
            print(f"[+] Packaged preprocessor asset: {p_file}")

    # Copy Isolation Forest if exists (for dual anomaly + classification)
    iso_path = models_dir / "isolation_forest.joblib"
    if iso_path.exists():
        shutil.copy2(iso_path, prod_dir / "isolation_forest.joblib")
        print(f"[+] Packaged auxiliary anomaly detector: isolation_forest.joblib")

    # Load metrics
    with open(source_metric_path, "r", encoding="utf-8") as f:
        selected_metrics = json.load(f)

    # 3. Create Production Deployment Manifest
    manifest = {
        "project": "AI Cyber Defense: Intrusion Detection & Autonomous Response",
        "selected_model": selected_model,
        "model_file": target_filename,
        "version": "1.0.0",
        "selection_mode": "manual_override" if admin_override else "automatic_best_validation",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "evaluation_summary": {
            "accuracy": selected_metrics.get("accuracy"),
            "balanced_accuracy": selected_metrics.get("balanced_accuracy"),
            "macro_f1": selected_metrics.get("macro_f1"),
            "weighted_f1": selected_metrics.get("weighted_f1"),
            "throughput_samples_per_sec": selected_metrics.get("throughput_samples_per_sec"),
            "latency_ms_per_sample": selected_metrics.get("latency_ms_per_sample"),
        },
        "artifacts": os.listdir(prod_dir),
    }

    manifest_path = prod_dir / "production_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=4)

    print("\n" + "=" * 80)
    print(f"[OK] Production deployment package ready at: {prod_dir}")
    print(f"[OK] Production manifest saved to: {manifest_path}")
    print("=" * 80)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Select Champion Model for Deployment")
    parser.add_argument("--config", default="configs/training.yaml")
    parser.add_argument("--override", default=None, help="Administrator override (e.g. 'XGBoost', 'LightGBM')")
    args = parser.parse_args()

    select_and_package_model(config_path=args.config, admin_override=args.override)

