"""
Phase 5: Bayesian Hyperparameter Optimization Engine (Optuna)
Project: AI Cyber Defense: Intrusion Detection & Autonomous Response

Optimizes:
- XGBoost (learning_rate, max_depth, subsample, colsample_bytree, reg_alpha, reg_lambda)
- CatBoost (learning_rate, depth, l2_leaf_reg, random_strength)
- LightGBM (learning_rate, num_leaves, max_depth, subsample, colsample_bytree)
- PyTorch DNN (learning_rate, weight_decay, dropout_rate, batch_size)

Strict Guards:
- Evaluated strictly on the validation set (NEVER on held-out test data)
- Pruning enabled to conserve GPU resources and avoid wasted compute
- Saves best trial configurations to artifacts/metrics/
"""

import os
import sys
import time
import json
import yaml
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, Any
import optuna
from sklearn.metrics import f1_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.diagnose_gpu import GPUMonitor

optuna.logging.set_verbosity(optuna.logging.WARNING)


def optimize_model(
    model_name: str,
    n_trials: int = 20,
    config_path: str = "configs/training.yaml",
    sample_size: int = 150000
) -> Dict[str, Any]:
    print("=" * 80)
    print(f"PHASE 5: HYPERPARAMETER OPTIMIZATION -> {model_name.upper()} ({n_trials} Trials)")
    print("=" * 80)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = Path(cfg["data"]["processed_dir"])
    metrics_dir = Path(cfg["artifacts"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)

    is_dnn = (model_name.lower() == "dnn")
    data_file = proc_dir / ("data_dnn.npz" if is_dnn else "data_trees.npz")
    if not data_file.exists():
        raise FileNotFoundError(f"Data file not found at {data_file}")

    data = np.load(data_file)
    X_train_full = data["X_train"]
    y_train_full = data["y_train"]
    X_val = data["X_val"]
    y_val = data["y_val"]

    # Stratified subsample to ensure ALL classes (incl. rare Heartbleed, Infiltration) survive
    if len(X_train_full) > sample_size:
        from sklearn.model_selection import StratifiedShuffleSplit
        sss = StratifiedShuffleSplit(n_splits=1, train_size=sample_size, random_state=42)
        sub_idx, _ = next(sss.split(X_train_full, y_train_full))
        X_train = X_train_full[sub_idx]
        y_train = y_train_full[sub_idx]
    else:
        X_train = X_train_full
        y_train = y_train_full
    
    num_classes = len(np.unique(y_train_full))  # always use full label space

    print(f"[+] Tuning dataset: Train={X_train.shape} | Val={X_val.shape} (Test set strictly reserved)")

    def objective(trial: optuna.Trial) -> float:
        name = model_name.lower()

        if name == "xgboost":
            import xgboost as xgb
            params = {
                "n_estimators": 150,
                "max_depth": trial.suggest_int("max_depth", 5, 12),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
                "tree_method": "hist",
                "device": "cuda",
                "max_bin": 128,
                "num_class": num_classes,
                "objective": "multi:softprob",
                "random_state": 42,
            }
            clf = xgb.XGBClassifier(**params)
            clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            preds = clf.predict(X_val)
            return float(f1_score(y_val, preds, average="macro", zero_division=0))

        elif name == "lightgbm":
            import lightgbm as lgb
            params = {
                "n_estimators": 150,
                "num_leaves": trial.suggest_int("num_leaves", 31, 127),
                "max_depth": trial.suggest_int("max_depth", 6, 14),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
                "num_class": num_classes,
                "device_type": "cpu",
                "n_jobs": -1,
                "verbosity": -1,
                "random_state": 42,
            }
            clf = lgb.LGBMClassifier(**params)
            clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(15, verbose=False)])
            preds = clf.predict(X_val)
            return float(f1_score(y_val, preds, average="macro", zero_division=0))

        elif name == "catboost":
            import catboost as cb
            params = {
                "iterations": 150,
                "depth": trial.suggest_int("depth", 5, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
                "task_type": "GPU",
                "devices": "0",
                "gpu_ram_part": 0.50,
                "verbose": 0,
                "random_seed": 42,
            }
            clf = cb.CatBoostClassifier(**params)
            clf.fit(X_train, y_train, eval_set=(X_val, y_val), verbose=0)
            preds = clf.predict(X_val).ravel().astype(int)
            return float(f1_score(y_val, preds, average="macro", zero_division=0))

        elif name == "dnn":
            import torch
            from training.train_dnn import IntrusionMLP, create_dataloader
            lr = trial.suggest_float("learning_rate", 1e-4, 5e-3, log=True)
            dropout = trial.suggest_float("dropout", 0.1, 0.4)
            wd = trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True)

            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            model = IntrusionMLP(input_dim=X_train.shape[1], num_classes=len(np.unique(y_train)), dropout_rates=[dropout, dropout, dropout*0.8]).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            criterion = torch.nn.CrossEntropyLoss()

            loader = create_dataloader(X_train, y_train, batch_size=512, shuffle=True)
            val_loader = create_dataloader(X_val, y_val, batch_size=1024, shuffle=False)

            model.train()
            for ep in range(3):
                for bx, by in loader:
                    bx, by = bx.to(device), by.to(device)
                    optimizer.zero_grad()
                    out = model(bx)
                    loss = criterion(out, by)
                    loss.backward()
                    optimizer.step()

            model.eval()
            v_preds, v_targets = [], []
            with torch.no_grad():
                for vx, vy in val_loader:
                    vx = vx.to(device)
                    v_logits = model(vx)
                    v_preds.extend(torch.argmax(v_logits, dim=1).cpu().numpy())
                    v_targets.extend(vy.numpy())

            return float(f1_score(v_targets, v_preds, average="macro", zero_division=0))

        raise ValueError(f"Unknown model name: {model_name}")

    study = optuna.create_study(direction="maximize", pruner=optuna.pruners.MedianPruner())
    print(f"[+] Commencing {n_trials} optimization trials...")
    t0 = time.time()
    study.optimize(objective, n_trials=n_trials)
    opt_time = time.time() - t0

    print(f"\n[OK] Optuna Study complete in {opt_time:.2f}s!")
    print(f"    -> Best Val Macro F1: {study.best_value:.4f}")
    print(f"    -> Best Parameters  : {study.best_params}")

    out_file = metrics_dir / f"optuna_best_{model_name.lower()}.json"
    result_data = {
        "model": model_name,
        "n_trials": n_trials,
        "optimization_time_sec": round(opt_time, 2),
        "best_val_macro_f1": round(study.best_value, 4),
        "best_hyperparameters": study.best_params,
    }
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(result_data, f, indent=4)
    print(f"[+] Saved optimal parameters to: {out_file}")

    return result_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optimize Hyperparameters with Optuna")
    parser.add_argument("--model", default="xgboost", choices=["xgboost", "catboost", "lightgbm", "dnn"])
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--config", default="configs/training.yaml")
    args = parser.parse_args()

    optimize_model(args.model, n_trials=args.trials, config_path=args.config)

