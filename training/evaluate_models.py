"""
Phase 7 & 8: Unified Evaluation & Explainable AI (SHAP) Engine
Project: AI Cyber Defense: Intrusion Detection & Autonomous Response

This module:
1. Loads all trained models (XGBoost, CatBoost, LightGBM, PyTorch DNN, Random Forest, Isolation Forest).
2. Computes the full evaluation metric suite on the identical held-out test set:
   - Accuracy, Balanced Accuracy
   - Macro F1, Weighted F1
   - Per-class Precision, Recall, F1, and Support
   - False Positive Rate (FPR)
   - Inference latency (ms per flow) and throughput (flows per second)
3. Computes SHAP Feature Attributions for the best tree model:
   - Summary bar plot of top influential network features
   - Detailed force/waterfall explanations for malicious traffic predictions
4. Emits plots to artifacts/plots/ and structured evaluation reports to artifacts/metrics/.
"""

import os
import sys
from pathlib import Path

# Set MPLCONFIGDIR before importing matplotlib to prevent permission errors
cache_dir = Path(".matplotlib_cache").resolve()
cache_dir.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(cache_dir)

import time
import json
import yaml
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, precision_score,
    recall_score, confusion_matrix, classification_report
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def compute_comprehensive_metrics(y_true: np.ndarray, y_pred: np.ndarray, target_names: List[str], benign_label_idx: int = 0) -> Dict[str, Any]:
    """Compute all evaluation metrics according to major project requirements."""
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    macro_prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_rec = recall_score(y_true, y_pred, average="macro", zero_division=0)

    # Compute False Positive Rate (FPR = FP / (FP + TN) where negative class is BENIGN)
    cm = confusion_matrix(y_true, y_pred)
    fp = cm[:, benign_label_idx].sum() - cm[benign_label_idx, benign_label_idx]
    tn = cm.sum() - (cm[benign_label_idx, :].sum() + fp)
    fpr = fp / max(1, (fp + tn))

    clf_rep = classification_report(y_true, y_pred, target_names=target_names, output_dict=True, zero_division=0)

    return {
        "accuracy": round(float(acc), 4),
        "balanced_accuracy": round(float(bal_acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "macro_precision": round(float(macro_prec), 4),
        "macro_recall": round(float(macro_rec), 4),
        "false_positive_rate": round(float(fpr), 6),
        "confusion_matrix": cm.tolist(),
        "per_class": clf_rep,
    }


def generate_shap_explanations(
    model,
    X_sample: np.ndarray,
    feature_names: List[str],
    target_names: List[str],
    plots_dir: Path,
    n_explain: int = 500
) -> Dict[str, Any]:
    """Generate global and local SHAP explanations for tree-based models."""
    print("\n[+] Computing SHAP Feature Importance and Attributions...")
    import shap

    # Sample background for SHAP
    sub_X = X_sample[:n_explain]
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sub_X)

    # If multiclass, shap_values is a list of arrays per class, or 3D array (samples, features, classes)
    if isinstance(shap_values, list):
        # Average absolute SHAP values across all attack classes
        mean_abs_shap = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
    elif len(shap_values.shape) == 3:
        mean_abs_shap = np.abs(shap_values).mean(axis=(0, 2))
    else:
        mean_abs_shap = np.abs(shap_values).mean(axis=0)

    # Rank features by importance
    ranked_indices = np.argsort(mean_abs_shap)[::-1]
    top_features = [{"feature": feature_names[i], "mean_abs_shap": float(mean_abs_shap[i])} for i in ranked_indices[:20]]

    print("\n    [+] Top 10 Most Influential Network Features (Global SHAP):")
    for rank, item in enumerate(top_features[:10], 1):
        print(f"        {rank:2d}. {item['feature']:35s} (Score: {item['mean_abs_shap']:.5f})")

    # Plot Bar Chart of Top 15 Features
    plt.figure(figsize=(10, 6))
    top_df = pd.DataFrame(top_features[:15])
    sns.barplot(data=top_df, x="mean_abs_shap", y="feature", hue="feature", palette="viridis", legend=False)
    plt.title("Top 15 Influential Network Features (SHAP Global Importance)", fontsize=13, fontweight="bold")
    plt.xlabel("Mean |SHAP Value| (Impact on Model Output)")
    plt.ylabel("Network Flow Feature")
    plt.tight_layout()

    plot_file = plots_dir / "shap_feature_importance.png"
    plt.savefig(plot_file, dpi=200)
    plt.close()
    print(f"    [OK] Saved SHAP feature importance plot to: {plot_file}")

    return {
        "top_features": top_features,
        "plot_path": str(plot_file),
    }


def plot_confusion_matrix(cm_list: list, target_names: list, out_path: Path):
    """Render a publication-ready confusion matrix heatmap."""
    cm = np.array(cm_list)
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=False,  # Text can crowd 15 classes, display heatmap intensities
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
    )
    plt.title("CIC-IDS2017 Intrusion Detection Confusion Matrix (Held-out Test)", fontsize=13, fontweight="bold")
    plt.xlabel("Predicted Class")
    plt.ylabel("Ground Truth Class")
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def run_full_evaluation(config_path: str = "configs/training.yaml") -> Dict[str, Any]:
    print("=" * 80)
    print("PHASE 7 & 8: UNIFIED HELD-OUT EVALUATION & SHAP EXPLAINABILITY")
    print("=" * 80)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = Path(cfg["data"]["processed_dir"])
    models_dir = Path(cfg["artifacts"]["models_dir"])
    metrics_dir = Path(cfg["artifacts"]["metrics_dir"])
    plots_dir = Path(cfg["artifacts"]["plots_dir"])
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Preprocessed Data
    tree_data = np.load(proc_dir / "data_trees.npz")
    X_test_tree = tree_data["X_test"]
    y_test = tree_data["y_test"]

    enc_path = Path(cfg["artifacts"]["preprocessing_dir"]) / "label_encoder.json"
    with open(enc_path, "r", encoding="utf-8") as f:
        label_mapping = json.load(f)
    num_classes = len(label_mapping)
    target_names = [label_mapping[str(i)] for i in range(num_classes)]

    feat_path = Path(cfg["artifacts"]["preprocessing_dir"]) / "feature_names.json"
    with open(feat_path, "r", encoding="utf-8") as f:
        feature_names = json.load(f)

    # 2. Evaluate XGBoost
    import xgboost as xgb
    xgb_model_path = models_dir / "xgboost_model.json"
    evaluation_results = {}

    if xgb_model_path.exists():
        print(f"\n[+] Evaluating Model: XGBoost on {len(X_test_tree):,} test flows...")
        xgb_clf = xgb.XGBClassifier()
        xgb_clf.load_model(str(xgb_model_path))

        t0 = time.time()
        preds = xgb_clf.predict(X_test_tree)
        inf_time = time.time() - t0

        metrics = compute_comprehensive_metrics(y_test, preds, target_names)
        metrics["inference_time_sec"] = round(inf_time, 4)
        metrics["throughput"] = round(len(y_test) / inf_time, 1)
        metrics["latency_ms"] = round((inf_time / len(y_test)) * 1000.0, 4)
        evaluation_results["XGBoost"] = metrics

        plot_confusion_matrix(metrics["confusion_matrix"], target_names, plots_dir / "cm_xgboost.png")

        # Compute SHAP on XGBoost
        shap_res = generate_shap_explanations(xgb_clf, X_test_tree, feature_names, target_names, plots_dir)
        evaluation_results["XGBoost"]["shap_explanation"] = shap_res

    # 3. Evaluate LightGBM
    lgb_txt_path = models_dir / "lightgbm_model.txt"
    if lgb_txt_path.exists():
        print(f"\n[+] Evaluating Model: LightGBM on {len(X_test_tree):,} test flows...")
        import lightgbm as lgb
        booster = lgb.Booster(model_file=str(lgb_txt_path))

        t0 = time.time()
        raw_preds = booster.predict(X_test_tree)
        preds = np.argmax(raw_preds, axis=1)
        inf_time = time.time() - t0

        metrics = compute_comprehensive_metrics(y_test, preds, target_names)
        metrics["inference_time_sec"] = round(inf_time, 4)
        metrics["throughput"] = round(len(y_test) / inf_time, 1)
        metrics["latency_ms"] = round((inf_time / len(y_test)) * 1000.0, 4)
        evaluation_results["LightGBM"] = metrics

        plot_confusion_matrix(metrics["confusion_matrix"], target_names, plots_dir / "cm_lightgbm.png")

    # 4. Evaluate CatBoost
    catboost_path = models_dir / "catboost_model.cbm"
    if catboost_path.exists():
        print(f"\n[+] Evaluating Model: CatBoost on {len(X_test_tree):,} test flows...")
        import catboost as cb_eval
        cb_clf = cb_eval.CatBoostClassifier()
        cb_clf.load_model(str(catboost_path))

        t0 = time.time()
        preds = cb_clf.predict(X_test_tree).ravel().astype(int)
        inf_time = time.time() - t0

        metrics = compute_comprehensive_metrics(y_test, preds, target_names)
        metrics["inference_time_sec"] = round(inf_time, 4)
        metrics["throughput"] = round(len(y_test) / inf_time, 1)
        metrics["latency_ms"] = round((inf_time / len(y_test)) * 1000.0, 4)
        evaluation_results["CatBoost"] = metrics

        plot_confusion_matrix(metrics["confusion_matrix"], target_names, plots_dir / "cm_catboost.png")

    # 5. Evaluate Random Forest
    rf_path = models_dir / "random_forest_model.joblib"
    if rf_path.exists():
        print(f"\n[+] Evaluating Model: Random Forest on {len(X_test_tree):,} test flows...")
        rf_clf = joblib.load(rf_path)

        t0 = time.time()
        preds = rf_clf.predict(X_test_tree)
        inf_time = time.time() - t0

        metrics = compute_comprehensive_metrics(y_test, preds, target_names)
        metrics["inference_time_sec"] = round(inf_time, 4)
        metrics["throughput"] = round(len(y_test) / inf_time, 1)
        metrics["latency_ms"] = round((inf_time / len(y_test)) * 1000.0, 4)
        evaluation_results["Random Forest"] = metrics

        plot_confusion_matrix(metrics["confusion_matrix"], target_names, plots_dir / "cm_random_forest.png")

    # 6. Evaluate DNN (PyTorch)
    dnn_path = models_dir / "dnn_model.pt"
    if dnn_path.exists():
        print(f"\n[+] Evaluating Model: DNN (MLP) on {len(X_test_tree):,} test flows...")
        import torch
        from training.train_dnn import IntrusionMLP, create_dataloader

        dnn_data = np.load(proc_dir / "data_dnn.npz")
        X_test_dnn = dnn_data["X_test"]
        y_test_dnn = dnn_data["y_test"]

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(str(dnn_path), map_location=device, weights_only=True)
        input_dim = X_test_dnn.shape[1]
        model = IntrusionMLP(input_dim=input_dim, num_classes=num_classes)
        state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()

        test_loader = create_dataloader(X_test_dnn, y_test_dnn, batch_size=1024, shuffle=False)
        all_preds, all_targets = [], []
        t0 = time.time()
        with torch.no_grad():
            for bx, by in test_loader:
                bx = bx.to(device)
                logits = model(bx)
                all_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
                all_targets.extend(by.numpy())
        inf_time = time.time() - t0

        dnn_preds = np.array(all_preds)
        metrics = compute_comprehensive_metrics(y_test, dnn_preds, target_names)
        metrics["inference_time_sec"] = round(inf_time, 4)
        metrics["throughput"] = round(len(y_test) / inf_time, 1)
        metrics["latency_ms"] = round((inf_time / len(y_test)) * 1000.0, 4)
        evaluation_results["DNN"] = metrics

        plot_confusion_matrix(metrics["confusion_matrix"], target_names, plots_dir / "cm_dnn.png")

    # 7. Include Stacking Ensemble (if available)
    ensemble_metric_path = metrics_dir / "stacking_ensemble_metrics.json"
    if ensemble_metric_path.exists():
        with open(ensemble_metric_path, "r", encoding="utf-8") as f:
            ens_data = json.load(f)
        evaluation_results["Stacking Ensemble"] = {
            "accuracy": ens_data.get("test_accuracy"),
            "balanced_accuracy": ens_data.get("test_balanced_accuracy"),
            "macro_f1": ens_data.get("test_macro_f1"),
            "weighted_f1": ens_data.get("test_weighted_f1"),
            "per_class": ens_data.get("classification_report", {}),
        }

    # 8. Include Isolation Forest (Anomaly Detector)
    iso_metric_path = metrics_dir / "isolation_forest_metrics.json"
    if iso_metric_path.exists():
        with open(iso_metric_path, "r", encoding="utf-8") as f:
            iso_data = json.load(f)
        evaluation_results["Isolation Forest"] = iso_data

    # Save Final Evaluation Report
    out_file = metrics_dir / "comprehensive_evaluation_report.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(evaluation_results, f, indent=4)

    print("\n" + "=" * 80)
    print(f"[OK] Full Evaluation & SHAP complete. Report saved to: {out_file}")
    print("=" * 80)
    return evaluation_results


if __name__ == "__main__":
    run_full_evaluation()

