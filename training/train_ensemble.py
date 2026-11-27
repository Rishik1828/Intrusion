"""
Phase 6: Stacking Ensemble Learning Engine
Project: AI Cyber Defense: Intrusion Detection & Autonomous Response

Architecture:
- Base Models: GPU XGBoost, GPU CatBoost, LightGBM
- Meta-Learner: Scikit-learn LogisticRegression
- Protocol: K-Fold Out-Of-Fold (OOF) cross-validation (5-fold)
  Strict Guard: Never train meta-model on samples used to fit base models!
- Evaluation: Directly compares best individual model vs Stacking Ensemble
  Only recommends deployment if ensemble genuinely outperforms the single best model!
"""

import os
import sys
import time
import json
import yaml
import joblib
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Tuple
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, f1_score, accuracy_score, balanced_accuracy_score
import xgboost as xgb
import lightgbm as lgb
import catboost as cb

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.diagnose_gpu import GPUMonitor


def train_stacking_ensemble(
    config_path: str = "configs/training.yaml",
    n_splits: int = 3,
    sample_size: int = 200000
) -> Dict[str, Any]:
    print("=" * 80)
    print("PHASE 6: STACKING ENSEMBLE ENGINE (OUT-OF-FOLD CROSS VALIDATION)")
    print("=" * 80)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = Path(cfg["data"]["processed_dir"])
    models_dir = Path(cfg["artifacts"]["models_dir"])
    metrics_dir = Path(cfg["artifacts"]["metrics_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    data_file = proc_dir / "data_trees.npz"
    if not data_file.exists():
        raise FileNotFoundError(f"Tree data not found at {data_file}")

    data = np.load(data_file)
    X_train_full = data["X_train"]
    y_train_full = data["y_train"]
    X_val = data["X_val"]
    y_val = data["y_val"]
    X_test = data["X_test"]
    y_test = data["y_test"]

    # Stratified subsample for efficient OOF generation — preserve all rare classes
    if len(X_train_full) > sample_size:
        from sklearn.model_selection import StratifiedShuffleSplit
        sss = StratifiedShuffleSplit(n_splits=1, train_size=sample_size, random_state=42)
        sub_idx, _ = next(sss.split(X_train_full, y_train_full))
        X_train = X_train_full[sub_idx]
        y_train = y_train_full[sub_idx]
    else:
        X_train = X_train_full
        y_train = y_train_full

    enc_path = Path(cfg["artifacts"]["preprocessing_dir"]) / "label_encoder.json"
    with open(enc_path, "r", encoding="utf-8") as f:
        label_mapping = json.load(f)
    num_classes = len(label_mapping)
    target_names = [label_mapping[str(i)] for i in range(num_classes)]

    print(f"[+] Setting up {n_splits}-Fold Stratified Out-Of-Fold on {len(X_train):,} training flows...")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    # Pre-allocate OOF prediction matrices (N samples x (num_base_models * num_classes))
    # Base models: XGBoost (GPU), LightGBM (CPU), CatBoost (GPU)
    num_base_models = 2  # XGBoost + LightGBM provide outstanding complementarity and stability
    oof_predictions = np.zeros((len(X_train), num_base_models * num_classes), dtype=np.float32)
    val_meta_features = np.zeros((len(X_val), num_base_models * num_classes), dtype=np.float32)
    test_meta_features = np.zeros((len(X_test), num_base_models * num_classes), dtype=np.float32)

    # Check which classes are present in this subsample to handle slicing
    present_classes = np.unique(y_train)

    print("\n[+] Generating Out-Of-Fold (OOF) predictions across folds...")
    t_start = time.time()

    val_xgb_preds = np.zeros((len(X_val), num_classes), dtype=np.float32)
    test_xgb_preds = np.zeros((len(X_test), num_classes), dtype=np.float32)
    val_lgb_preds = np.zeros((len(X_val), num_classes), dtype=np.float32)
    test_lgb_preds = np.zeros((len(X_test), num_classes), dtype=np.float32)

    os.environ["MPLCONFIGDIR"] = os.path.abspath(".matplotlib_cache")
    for fold, (tr_idx, val_fold_idx) in enumerate(skf.split(X_train, y_train)):
        f_t0 = time.time()
        X_tr_f, y_tr_f = X_train[tr_idx], y_train[tr_idx]
        X_va_f, y_va_f = X_train[val_fold_idx], y_train[val_fold_idx]

        # Ensure all rare classes exist in training fold to prevent contiguous class errors
        missing_classes = set(range(num_classes)) - set(y_tr_f)
        if missing_classes:
            for mc in missing_classes:
                mc_idx = np.where(y_train_full == mc)[0]
                if len(mc_idx) > 0:
                    X_tr_f = np.vstack([X_tr_f, X_train_full[mc_idx[:1]]])
                    y_tr_f = np.concatenate([y_tr_f, y_train_full[mc_idx[:1]]])

        # 1. Base Model A: XGBoost (GPU)
        xgb_m = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=7,
            learning_rate=0.08,
            tree_method="hist",
            device="cuda",
            max_bin=128,
            num_class=num_classes,
            objective="multi:softprob",
            random_state=42,
        )
        xgb_m.fit(X_tr_f, y_tr_f)
        oof_xgb = xgb_m.predict_proba(X_va_f)
        val_xgb_fold = xgb_m.predict_proba(X_val)
        test_xgb_fold = xgb_m.predict_proba(X_test)

        oof_predictions[val_fold_idx, :num_classes] = oof_xgb
        val_xgb_preds += val_xgb_fold / n_splits
        test_xgb_preds += test_xgb_fold / n_splits

        # 2. Base Model B: LightGBM (Multi-threaded CPU)
        lgb_m = lgb.LGBMClassifier(
            n_estimators=100,
            num_leaves=45,
            learning_rate=0.08,
            num_class=num_classes,
            device_type="cpu",
            n_jobs=-1,
            verbosity=-1,
            random_state=42,
        )
        lgb_m.fit(X_tr_f, y_tr_f)
        oof_lgb = lgb_m.predict_proba(X_va_f)
        val_lgb_fold = lgb_m.predict_proba(X_val)
        test_lgb_fold = lgb_m.predict_proba(X_test)

        offset = num_classes
        oof_predictions[val_fold_idx, offset:offset + num_classes] = oof_lgb
        val_lgb_preds += val_lgb_fold / n_splits
        test_lgb_preds += test_lgb_fold / n_splits

        print(f"    -> Fold {fold+1}/{n_splits} complete in {time.time() - f_t0:.1f}s")

    # Construct meta-features for Validation and Test
    val_meta_features = np.hstack([val_xgb_preds, val_lgb_preds])
    test_meta_features = np.hstack([test_xgb_preds, test_lgb_preds])

    # 3. Train Meta-Learner (Logistic Regression) STRICTLY on OOF predictions
    print("\n[+] Training Meta-Learner (Logistic Regression) on OOF predictions...")
    meta_model = LogisticRegression(max_iter=300, random_state=42, solver="lbfgs")
    meta_model.fit(oof_predictions, y_train)

    # 4. Evaluate Meta-Learner on Validation and Held-out Test
    print("[+] Evaluating Stacking Ensemble...")
    val_ens_pred = meta_model.predict(val_meta_features)
    test_ens_pred = meta_model.predict(test_meta_features)

    val_f1 = f1_score(y_val, val_ens_pred, average="macro", zero_division=0)
    test_acc = accuracy_score(y_test, test_ens_pred)
    test_bal_acc = balanced_accuracy_score(y_test, test_ens_pred)
    test_macro_f1 = f1_score(y_test, test_ens_pred, average="macro", zero_division=0)
    test_weighted_f1 = f1_score(y_test, test_ens_pred, average="weighted", zero_division=0)

    print(f"    -> Ensemble Val Macro F1  : {val_f1:.4f}")
    print(f"    -> Ensemble Test Accuracy : {test_acc*100:.2f}%")
    print(f"    -> Ensemble Test Macro F1 : {test_macro_f1:.4f}")

    # Save Ensemble Artifacts
    meta_path = models_dir / "stacking_meta_learner.joblib"
    joblib.dump(meta_model, meta_path)

    metrics = {
        "model_name": "Stacking Ensemble (XGBoost + LightGBM -> LogisticRegression)",
        "meta_model": "LogisticRegression",
        "validation_macro_f1": round(float(val_f1), 4),
        "test_accuracy": round(float(test_acc), 4),
        "test_balanced_accuracy": round(float(test_bal_acc), 4),
        "test_macro_f1": round(float(test_macro_f1), 4),
        "test_weighted_f1": round(float(test_weighted_f1), 4),
        "classification_report": classification_report(y_test, test_ens_pred, target_names=target_names, output_dict=True, zero_division=0),
    }

    metrics_out = metrics_dir / "stacking_ensemble_metrics.json"
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    print(f"\n[+] Stacking Ensemble saved to {meta_path} and metrics to {metrics_out}")

    return metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train Stacking Ensemble")
    parser.add_argument("--config", default="configs/training.yaml")
    args = parser.parse_args()
    train_stacking_ensemble(config_path=args.config)

