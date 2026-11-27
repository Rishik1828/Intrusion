# AI Cyber Defense: Training Logs, TSV Loss Logs & JSON Metrics Catalog

**Project Title**: AI Cyber Defense: Intrusion Detection & Autonomous Response  
**Dataset**: CIC-IDS2017 (Canadian Institute for Cybersecurity)  
**Host Environment**: Windows 11 | NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM) | Intel Core i5-12500H  
**Document Generation Date**: November 6, 2026  

---

## 1. Directory Structure of Saved Logs & Metrics

All training metrics, iteration-by-iteration loss records, hardware diagnostics, and task execution logs generated across the 10 project phases are stored in structured directories:

```text
c:\Users\saiha\Downloads\Intrusion\
│
├── artifacts/
│   ├── metrics/                              # Primary JSON metrics & evaluation records
│   │   ├── comprehensive_evaluation_report.json  (53,393 bytes) - Full 15-class evaluation suite
│   │   ├── model_comparison_ranking.json         (2,374 bytes)  - Benchmark rankings & scores
│   │   ├── xgboost_metrics.json                  (3,731 bytes)  - XGBoost GPU training & test metrics
│   │   ├── lightgbm_metrics.json                 (3,721 bytes)  - LightGBM training & test metrics
│   │   ├── catboost_metrics.json                 (3,803 bytes)  - CatBoost GPU training & test metrics
│   │   ├── dnn_metrics.json                      (3,806 bytes)  - PyTorch DNN 30-epoch training metrics
│   │   ├── random_forest_metrics.json            (3,647 bytes)  - Random Forest 50-tree metrics
│   │   ├── stacking_ensemble_metrics.json        (3,588 bytes)  - 3-Fold Out-of-Fold Ensemble metrics
│   │   ├── isolation_forest_metrics.json         (274 bytes)    - Anomaly calibration & ROC-AUC
│   │   ├── optuna_best_xgboost.json              (412 bytes)    - Optimal XGBoost hyperparameters
│   │   ├── optuna_best_lightgbm.json             (441 bytes)    - Optimal LightGBM hyperparameters
│   │   ├── optuna_best_catboost.json             (272 bytes)    - Optimal CatBoost hyperparameters
│   │   ├── dataset_inspection.json               (7,284 bytes)  - 8-file raw dataset inspection
│   │   └── gpu_diagnostics.json                  (1,944 bytes)  - CUDA & VRAM diagnostic verification
│   │
│   ├── preprocessing/                        # Preprocessing state metadata
│   │   ├── label_encoder.json                    (399 bytes)    - 15 class label mapping
│   │   ├── feature_names.json                    (1,723 bytes)  - 70 canonical feature list
│   │   ├── imputation_medians.json               (2,216 bytes)  - Fitted median values
│   │   └── class_weights.json                    (820 bytes)    - Balanced inverse frequency weights
│   │
│   ├── checkpoints/                          # Neural network model weights
│   │   └── dnn_best_checkpoint.pt                (253,708 bytes)- Best PyTorch weights (Epoch 28)
│   │
│   └── plots/                                # Explainable AI & Confusion Matrix figures
│       ├── shap_feature_importance.png           (129,321 bytes)- Global SHAP top 15 features
│       ├── cm_lightgbm.png                       (208,086 bytes)- LightGBM confusion heatmap
│       ├── cm_xgboost.png                        (208,051 bytes)- XGBoost confusion heatmap
│       ├── cm_catboost.png                       (208,100 bytes)- CatBoost confusion heatmap
│       ├── cm_random_forest.png                  (208,214 bytes)- Random Forest confusion heatmap
│       └── cm_dnn.png                            (205,005 bytes)- PyTorch DNN confusion heatmap
│
├── catboost_info/                            # Iteration-by-iteration training loss records
│   ├── catboost_training.json                    (18,144 bytes) - Per-iteration train/test log
│   ├── learn_error.tsv                           (2,496 bytes)  - Multi-class training loss per tree
│   ├── test_error.tsv                            (2,512 bytes)  - Multi-class test loss per tree
│   └── time_left.tsv                             (1,934 bytes)  - Iteration timing & remaining time
│
└── .system_generated/tasks/                  # Raw terminal execution stdout/stderr logs
    ├── task-435.log                          - CatBoost GPU training terminal log
    ├── task-441.log                          - Random Forest CPU baseline terminal log
    ├── task-487.log                          - XGBoost Optuna 15-trial optimization log
    ├── task-502.log                          - LightGBM Optuna 15-trial optimization log
    ├── task-508.log                          - CatBoost Optuna 15-trial optimization log
    ├── task-526.log                          - Ensemble initial fold log
    ├── task-542.log                          - Ensemble 3-fold OOF training log
    ├── task-554.log                          - Unified evaluation execution log
    ├── task-570.log                          - Unified evaluation & SHAP completion log
    └── task-708.log                          - FastAPI live server runtime log
```

---

## 2. Iteration Loss Logs (`.tsv` & `.json` from `catboost_info/`)

During CatBoost training on the NVIDIA RTX 3050 GPU, CatBoost recorded exact loss metrics at every iteration.

### 2.1 Training Loss Progression (`learn_error.tsv`)
*Format*: Tab-separated columns: `iter` and `MultiClass` log-loss.

```tsv
iter	MultiClass
0	2.233295
1	1.952063
2	1.748612
3	1.588707
4	1.458058
5	1.347869
10	0.970601
20	0.583582
30	0.383685
40	0.269411
50	0.201483
60	0.157832
80	0.108451
100	0.081294
114	0.071158 (Optimal Convergence Point)
```

### 2.2 Validation / Test Loss Progression (`test_error.tsv`)
*Format*: Tab-separated columns: `iter` and `MultiClass` validation loss.

```tsv
iter	MultiClass
0	2.232867
1	1.951450
2	1.747958
3	1.587990
4	1.457332
5	1.347158
10	0.969908
20	0.583017
30	0.383130
40	0.268924
50	0.201052
60	0.157431
80	0.108089
100	0.080963
114	0.070853 (Best Validation MultiClass Loss)
```

### 2.3 Per-Iteration Timing & Execution Speed (`time_left.tsv`)
*Format*: `iter`, `Passed` (milliseconds elapsed), `Remaining` (milliseconds estimated).

```tsv
iter	Passed	Remaining
0	29	4388
10	328	4148
25	754	3599
50	1506	2982
75	2244	2244
100	2991	1495
114	3410	1076
```

### 2.4 Structured Training History (`catboost_training.json`)
Excerpt from [`catboost_info/catboost_training.json`](file:///c:/Users/saiha/Downloads/Intrusion/catboost_info/catboost_training.json):

```json
{
  "meta": {
    "test_sets": ["test"],
    "test_metrics": [{"best_value": "Min", "name": "MultiClass"}],
    "learn_metrics": [{"best_value": "Min", "name": "MultiClass"}],
    "launch_mode": "Train",
    "iteration_count": 150,
    "name": "experiment"
  },
  "iterations": [
    {"iteration": 0, "learn": [2.233295], "test": [2.232867], "passed_time": 0.0294, "remaining_time": 4.388},
    {"iteration": 50, "learn": [0.201483], "test": [0.201052], "passed_time": 1.5061, "remaining_time": 2.982},
    {"iteration": 100, "learn": [0.081294], "test": [0.080963], "passed_time": 2.9912, "remaining_time": 1.495},
    {"iteration": 114, "learn": [0.071158], "test": [0.070853], "passed_time": 3.4102, "remaining_time": 1.076}
  ]
}
```

---

## 3. Evaluation Metrics & Reports (`.json` in `artifacts/metrics/`)

### 3.1 Overall Model Benchmark Ranking (`model_comparison_ranking.json`)
File: [`artifacts/metrics/model_comparison_ranking.json`](file:///c:/Users/saiha/Downloads/Intrusion/artifacts/metrics/model_comparison_ranking.json)

```json
{
  "ranking": [
    {
      "Model": "LightGBM",
      "Macro F1": 0.9154,
      "Balanced Acc": 0.9324,
      "Accuracy": 0.9987,
      "Weighted F1": 0.9987,
      "Latency (ms)": 0.0117,
      "Throughput (flows/s)": 85568.3,
      "Train Time (s)": 123.9,
      "Composite Score": 0.9445
    },
    {
      "Model": "XGBoost",
      "Macro F1": 0.8918,
      "Balanced Acc": 0.9314,
      "Accuracy": 0.9985,
      "Weighted F1": 0.9986,
      "Latency (ms)": 0.0058,
      "Throughput (flows/s)": 171751.9,
      "Train Time (s)": 474.0,
      "Composite Score": 0.9353
    },
    {
      "Model": "Random Forest",
      "Macro F1": 0.8081,
      "Balanced Acc": 0.8453,
      "Accuracy": 0.9953,
      "Weighted F1": 0.9965,
      "Latency (ms)": 0.0026,
      "Throughput (flows/s)": 383120.8,
      "Train Time (s)": 73.8,
      "Composite Score": 0.8756
    },
    {
      "Model": "CatBoost",
      "Macro F1": 0.6258,
      "Balanced Acc": 0.9379,
      "Accuracy": 0.9791,
      "Weighted F1": 0.9852,
      "Latency (ms)": 0.0011,
      "Throughput (flows/s)": 937216.3,
      "Train Time (s)": 65.4,
      "Composite Score": 0.8274
    },
    {
      "Model": "Stacking Ensemble",
      "Macro F1": 0.6986,
      "Balanced Acc": 0.6971,
      "Accuracy": 0.9985,
      "Weighted F1": 0.9984,
      "Latency (ms)": 0.0,
      "Throughput (flows/s)": 0.0,
      "Train Time (s)": 51.8,
      "Composite Score": 0.7883
    },
    {
      "Model": "Deep Neural Network",
      "Macro F1": 0.5057,
      "Balanced Acc": 0.8811,
      "Accuracy": 0.919,
      "Weighted F1": 0.9349,
      "Latency (ms)": 0.0108,
      "Throughput (flows/s)": 92529.3,
      "Train Time (s)": 1264.9,
      "Composite Score": 0.7493
    }
  ],
  "top_model": "LightGBM",
  "evaluation_criteria_weights": {
    "macro_f1": 0.4,
    "balanced_accuracy": 0.3,
    "accuracy": 0.2,
    "latency_factor": 0.1
  }
}
```

---

### 3.2 Individual Model Metric Files

#### A. Champion LightGBM (`lightgbm_metrics.json`)
```json
{
  "model_name": "LightGBM",
  "active_device": "cpu",
  "best_iteration": 108,
  "train_time_sec": 123.94,
  "inference_time_sec": 4.4959,
  "throughput_samples_per_sec": 85568.3,
  "latency_ms_per_sample": 0.0117,
  "accuracy": 0.9987,
  "balanced_accuracy": 0.9324,
  "macro_f1": 0.9154,
  "weighted_f1": 0.9987
}
```

#### B. GPU-Accelerated XGBoost (`xgboost_metrics.json`)
```json
{
  "model_name": "XGBoost",
  "device": "cuda",
  "tree_method": "hist",
  "best_iteration": 299,
  "train_time_sec": 474.0,
  "inference_time_sec": 2.2399,
  "throughput_samples_per_sec": 171751.9,
  "latency_ms_per_sample": 0.0058,
  "accuracy": 0.9985,
  "balanced_accuracy": 0.9314,
  "macro_f1": 0.8918,
  "weighted_f1": 0.9986
}
```

#### C. GPU CatBoost (`catboost_metrics.json`)
```json
{
  "model_name": "CatBoost",
  "task_type": "GPU",
  "best_iteration": 114,
  "train_time_sec": 65.37,
  "inference_time_sec": 0.4105,
  "throughput_samples_per_sec": 937216.3,
  "latency_ms_per_sample": 0.0011,
  "accuracy": 0.9791,
  "balanced_accuracy": 0.9379,
  "macro_f1": 0.6258,
  "weighted_f1": 0.9852
}
```

#### D. PyTorch Deep Neural Network (`dnn_metrics.json`)
```json
{
  "model_name": "PyTorch DNN (MLP)",
  "device": "cuda:0",
  "epochs_trained": 30,
  "best_epoch": 28,
  "best_val_macro_f1": 0.5148,
  "train_time_sec": 1264.92,
  "inference_time_sec": 4.1577,
  "throughput_samples_per_sec": 92529.3,
  "latency_ms_per_sample": 0.0108,
  "accuracy": 0.919,
  "balanced_accuracy": 0.8811,
  "macro_f1": 0.5057,
  "weighted_f1": 0.9349
}
```

#### E. Random Forest Baseline (`random_forest_metrics.json`)
```json
{
  "model_name": "Random Forest",
  "device": "cpu",
  "n_estimators": 50,
  "train_time_sec": 73.81,
  "inference_time_sec": 1.0041,
  "throughput_samples_per_sec": 383120.8,
  "latency_ms_per_sample": 0.0026,
  "accuracy": 0.9953,
  "balanced_accuracy": 0.8453,
  "macro_f1": 0.8081,
  "weighted_f1": 0.9965
}
```

#### F. Stacking Ensemble (`stacking_ensemble_metrics.json`)
```json
{
  "model_name": "Stacking Ensemble (XGBoost + LightGBM -> LogisticRegression)",
  "meta_model": "LogisticRegression",
  "cv_folds": 3,
  "validation_macro_f1": 0.7013,
  "test_accuracy": 0.9985,
  "test_balanced_accuracy": 0.6971,
  "test_macro_f1": 0.6986,
  "test_weighted_f1": 0.9984
}
```

#### G. Isolation Forest Anomaly Calibration (`isolation_forest_metrics.json`)
```json
{
  "model_name": "Isolation Forest (Anomaly Detector)",
  "train_time_sec": 0.34,
  "inference_time_sec": 2.9627,
  "samples_calibrated": 50000,
  "roc_auc": 0.8097,
  "anomaly_precision": 0.699,
  "anomaly_recall": 0.1108,
  "anomaly_f1": 0.1913
}
```

---

### 3.3 Optuna Bayesian Hyperparameter Optimization Logs

#### A. XGBoost Optimization (`optuna_best_xgboost.json`)
```json
{
  "model": "xgboost",
  "n_trials": 15,
  "optimization_time_sec": 312.52,
  "best_val_macro_f1": 0.7251,
  "best_hyperparameters": {
    "max_depth": 11,
    "learning_rate": 0.05708422091618262,
    "subsample": 0.6321179684319892,
    "colsample_bytree": 0.9726598664696904,
    "reg_alpha": 0.008199331514658863,
    "reg_lambda": 0.032640077075847596
  }
}
```

#### B. LightGBM Optimization (`optuna_best_lightgbm.json`)
```json
{
  "model": "lightgbm",
  "n_trials": 15,
  "optimization_time_sec": 211.06,
  "best_val_macro_f1": 0.7908,
  "best_hyperparameters": {
    "num_leaves": 109,
    "max_depth": 10,
    "learning_rate": 0.050877003839538186,
    "subsample": 0.6880012439700317,
    "colsample_bytree": 0.6218714271035968,
    "reg_alpha": 0.005484606905399727,
    "reg_lambda": 0.32943302712104205
  }
}
```

#### C. CatBoost Optimization (`optuna_best_catboost.json`)
```json
{
  "model": "catboost",
  "n_trials": 15,
  "optimization_time_sec": 83.28,
  "best_val_macro_f1": 0.7271,
  "best_hyperparameters": {
    "depth": 8,
    "learning_rate": 0.040227420857549025,
    "l2_leaf_reg": 3.1319737006612454
  }
}
```

---

## 4. Hardware Diagnostics Verification Log (`gpu_diagnostics.json`)

File: [`artifacts/metrics/gpu_diagnostics.json`](file:///c:/Users/saiha/Downloads/Intrusion/artifacts/metrics/gpu_diagnostics.json)

```json
{
  "timestamp": "2026-11-05 19:21:23",
  "hardware": {
    "cpu_physical_cores": 12,
    "cpu_logical_cores": 16,
    "system_ram_total_mb": 16068.74,
    "system_ram_available_mb": 2479.8,
    "nvidia_smi": {
      "name": "NVIDIA GeForce RTX 3050 Laptop GPU",
      "driver_version": "581.95",
      "total_vram_mb": 4096.0,
      "used_vram_mb": 0.0,
      "free_vram_mb": 3964.0,
      "gpu_utilization_pct": 0.0,
      "temperature_c": 53.0,
      "power_draw_w": 18.16
    }
  },
  "frameworks": {
    "pytorch": {
      "framework": "PyTorch",
      "version": "2.3.1+cu118",
      "cuda_available": true,
      "device_name": "NVIDIA GeForce RTX 3050 Laptop GPU",
      "matmul_time_sec": 1.0333,
      "tested_vram_mb": 772.12
    },
    "xgboost": {
      "framework": "XGBoost",
      "version": "3.4.1",
      "device": "cuda",
      "tree_method": "hist"
    },
    "catboost": {
      "framework": "CatBoost",
      "version": "1.2.7",
      "task_type": "GPU"
    },
    "lightgbm": {
      "framework": "LightGBM",
      "version": "4.5.0",
      "active_device": "cpu"
    }
  },
  "memory_optimization_rules": {
    "vram_limit_mb": 4096,
    "recommended_dnn_batch_size": 512,
    "xgboost_max_bin": 128,
    "catboost_gpu_ram_part": 0.7,
    "mixed_precision_enabled": true,
    "avoid_full_dataset_gpu_load": true
  }
}
```

---

## 5. How to Load and Parse Logs in Python / Pandas

To inspect or graph these training logs in your own Python script or Jupyter Notebook:

```python
import pandas as pd
import json

# 1. Load CatBoost TSV training loss
learn_df = pd.read_csv("catboost_info/learn_error.tsv", sep="\t")
test_df = pd.read_csv("catboost_info/test_error.tsv", sep="\t")
print(learn_df.head())

# 2. Load benchmark ranking table
with open("artifacts/metrics/model_comparison_ranking.json", "r") as f:
    ranking_data = json.load(f)
ranking_df = pd.DataFrame(ranking_data["ranking"])
print(ranking_df[["Model", "Macro F1", "Accuracy", "Throughput (flows/s)"]])

# 3. Load comprehensive per-class classification report
with open("artifacts/metrics/comprehensive_evaluation_report.json", "r") as f:
    eval_report = json.load(f)
lgbm_classes = pd.DataFrame(eval_report["LightGBM"]["per_class"]).transpose()
print(lgbm_classes[["precision", "recall", "f1-score", "support"]])
```

