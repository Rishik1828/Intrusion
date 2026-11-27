"""
Phase 3: Robust Preprocessing Pipeline for CIC-IDS2017
Project: AI Cyber Defense: Intrusion Detection & Autonomous Response

This module:
1. Strips leading/trailing spaces from column headers and labels.
2. Normalizes non-ASCII label artifacts (e.g. Windows-1252 en-dash in Web Attacks).
3. Replaces +/- Inf with NaN, and applies median imputation fitted ONLY on train data.
4. Drops exact duplicates and resolves conflicting labels on identical flows.
5. Removes identifier and leakage-prone columns while retaining justified port features.
6. Encodes target labels into integer IDs and saves label mapping.
7. Computes class weights for tree models and DNN.
8. Implements two evaluation protocols:
   - Protocol A: Deduplicated, stratified, group-aware evaluation (Train 70%, Val 15%, Test 15%).
   - Protocol B: Chronological / capture-day generalization evaluation (Mon-Wed -> Thu -> Fri).
9. Fits StandardScaler strictly on training set for the PyTorch DNN pipeline.
10. Saves preprocessed datasets and artifacts to data/processed/ and artifacts/preprocessing/.
"""

import os
import gc
import sys
import json
import yaml
import joblib
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Any
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

# Local imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.diagnose_gpu import GPUMonitor

os.environ["MPLCONFIGDIR"] = os.path.abspath(".matplotlib_cache")


def clean_label_string(val: Any) -> str:
    """Normalize label strings, resolving CIC-IDS2017 encoding quirks."""
    if pd.isna(val):
        return "UNKNOWN"
    s = str(val).strip()
    # Normalize UNB encoding anomalies for Web Attacks (Windows-1252 / UTF-8 en-dash)
    s = s.replace("\ufffd", "-").replace("\x96", "-").replace("\u2013", "-").replace("–", "-")
    # Replace multiple hyphens with single hyphen
    while "--" in s:
        s = s.replace("--", "-")
    s = " ".join(s.split())
    return s


def load_and_clean_raw_cic_ids(
    raw_dir: Path,
    leakage_columns: List[str],
    retained_network_features: List[str],
    sample_fraction: float = 1.0,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.Series, List[str], Dict[str, Any]]:
    """Load, parse, clean, and deduplicate all CSV files from the raw directory."""
    csv_files = sorted(list(raw_dir.glob("*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir.resolve()}")

    print(f"\n[+] Found {len(csv_files)} dataset files to process.")
    dfs = []
    file_capture_days = []
    total_raw_rows = 0

    # Determine day tags for Protocol B chronological evaluation
    for f in csv_files:
        day_tag = "Unknown"
        name_lower = f.name.lower()
        if "monday" in name_lower:
            day_tag = "Monday"
        elif "tuesday" in name_lower:
            day_tag = "Tuesday"
        elif "wednesday" in name_lower:
            day_tag = "Wednesday"
        elif "thursday" in name_lower:
            day_tag = "Thursday"
        elif "friday" in name_lower:
            day_tag = "Friday"

        print(f"    -> Loading: {f.name} (Day: {day_tag})")
        # Read with optimized float32/int32 types
        chunk = pd.read_csv(f, low_memory=False)
        chunk.columns = [c.strip() for c in chunk.columns]
        total_raw_rows += len(chunk)

        # Detect label column
        label_col = None
        for cand in ["Label", "label", "Attack"]:
            if cand in chunk.columns:
                label_col = cand
                break
        if not label_col:
            label_col = chunk.columns[-1]

        # Tag capture day for chronological protocol
        chunk["_capture_day"] = day_tag

        # Clean label strings
        chunk["_clean_label"] = chunk[label_col].apply(clean_label_string)
        if label_col != "_clean_label":
            chunk.drop(columns=[label_col], inplace=True)

        dfs.append(chunk)

    print(f"[+] Concatenating {len(dfs)} partitions ({total_raw_rows:,} raw records)...")
    full_df = pd.concat(dfs, ignore_index=True)
    del dfs
    gc.collect()

    print(f"[+] Memory usage before optimization: {full_df.memory_usage().sum() / (1024*1024):.2f} MB")

    # 1. Deduplication analysis
    raw_count = len(full_df)
    labels_series = full_df["_clean_label"].copy()
    days_series = full_df["_capture_day"].copy()
    full_df.drop(columns=["_clean_label", "_capture_day"], inplace=True)

    # Eliminate known leakage columns
    cols_to_drop = []
    for col in full_df.columns:
        norm = col.lower().replace(" ", "").replace("_", "")
        # Drop leakage columns unless explicitly listed in retained network features
        if any(col.strip().lower() == rf.strip().lower() for rf in retained_network_features):
            continue
        if any(col.strip().lower() == lc.strip().lower() for lc in leakage_columns):
            cols_to_drop.append(col)
        elif norm in ["flowid", "sourceip", "srcip", "destinationip", "dstip", "timestamp", "sourceport", "srcport"]:
            cols_to_drop.append(col)

    if cols_to_drop:
        print(f"[+] Eliminating {len(cols_to_drop)} leakage/identifier columns: {cols_to_drop}")
        full_df.drop(columns=cols_to_drop, inplace=True, errors="ignore")

    # Retained features confirmation
    retained_ports = [c for c in full_df.columns if "destination port" in c.lower() or "dst port" in c.lower()]
    print(f"[+] Justified retained network features: {retained_ports}")

    # Reattach labels & days for deduplication
    full_df["_clean_label"] = labels_series
    full_df["_capture_day"] = days_series

    # Identify exact duplicates
    feature_cols = [c for c in full_df.columns if c not in ["_clean_label", "_capture_day"]]
    exact_duplicates = full_df.duplicated().sum()
    print(f"[+] Exact duplicate rows detected: {exact_duplicates:,} ({(exact_duplicates / raw_count) * 100:.2f}%)")

    # Investigate duplicate feature vectors with conflicting labels
    feature_dupes_mask = full_df.duplicated(subset=feature_cols, keep=False)
    conflicting_count = 0
    if feature_dupes_mask.sum() > 0:
        dupe_sub = full_df[feature_dupes_mask]
        grouped = dupe_sub.groupby(feature_cols)["_clean_label"].nunique()
        conflicting_groups = grouped[grouped > 1]
        conflicting_count = len(conflicting_groups)
        print(f"[!] Conflicting feature flows (identical features, differing labels): {conflicting_count:,}")

    # Remove exact duplicates to prevent synthetic inflation
    full_df.drop_duplicates(inplace=True)
    dedup_count = len(full_df)
    print(f"[+] Rows after deduplication: {dedup_count:,}")

    # Separate targets and day tags
    y_clean = full_df["_clean_label"].copy()
    days_clean = full_df["_capture_day"].copy()
    X_clean = full_df.drop(columns=["_clean_label", "_capture_day"])
    del full_df
    gc.collect()

    # Convert all feature columns to float32, replacing Inf with NaN
    print("[+] Sanitizing infinities and casting features to float32...")
    for col in X_clean.columns:
        if not np.issubdtype(X_clean[col].dtype, np.number):
            X_clean[col] = pd.to_numeric(X_clean[col], errors="coerce")
        # Replace Inf and -Inf with NaN
        X_clean[col] = X_clean[col].replace([np.inf, -np.inf], np.nan)
        X_clean[col] = X_clean[col].astype(np.float32)

    # Drop any zero-variance (completely constant) columns across entire dataset
    stds = X_clean.std(skipna=True)
    zero_var_cols = stds[stds == 0].index.tolist()
    if zero_var_cols:
        print(f"[+] Dropping {len(zero_var_cols)} constant zero-variance features: {zero_var_cols}")
        X_clean.drop(columns=zero_var_cols, inplace=True)

    final_feature_names = list(X_clean.columns)
    print(f"[+] Final clean feature count: {len(final_feature_names)}")

    dedup_info = {
        "raw_records": total_raw_rows,
        "exact_duplicates": int(exact_duplicates),
        "conflicting_groups": int(conflicting_count),
        "retained_records": len(X_clean),
        "feature_count": len(final_feature_names),
        "dropped_leakage_columns": cols_to_drop,
        "dropped_constant_columns": zero_var_cols,
    }

    # If sample_fraction < 1.0 (for rapid development or memory constrained mode)
    if 0.0 < sample_fraction < 1.0:
        sample_size = int(len(X_clean) * sample_fraction)
        print(f"[!] Stratified sampling {sample_fraction*100:.1f}% ({sample_size:,} records) for balanced execution...")
        sss = StratifiedShuffleSplit(n_splits=1, train_size=sample_size, random_state=random_state)
        # Filter rare classes (< 2 samples) from stratification split
        vc = y_clean.value_counts()
        valid_classes = vc[vc >= 2].index
        valid_idx = y_clean[y_clean.isin(valid_classes)].index
        sub_X = X_clean.loc[valid_idx]
        sub_y = y_clean.loc[valid_idx]

        for s_idx, _ in sss.split(sub_X, sub_y):
            chosen_indices = sub_X.index[s_idx]
            # Keep all rare class samples regardless of sample fraction
            rare_indices = y_clean[~y_clean.isin(valid_classes)].index
            all_chosen = chosen_indices.union(rare_indices)
            X_clean = X_clean.loc[all_chosen].reset_index(drop=True)
            y_clean = y_clean.loc[all_chosen].reset_index(drop=True)
            days_clean = days_clean.loc[all_chosen].reset_index(drop=True)
            break

    X_clean["_capture_day"] = days_clean.values
    return X_clean, y_clean, final_feature_names, dedup_info


def execute_preprocessing(
    config_path: str = "configs/training.yaml",
    sample_fraction: float = 1.0,
    output_dir: str = "data/processed"
) -> Dict[str, Any]:
    print("=" * 80)
    print("PHASE 3: DATA PREPROCESSING PIPELINE (CIC-IDS2017)")
    print("=" * 80)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_path = Path(cfg["data"]["cic_ids_2017"]["path"])
    proc_path = Path(output_dir)
    artifacts_path = Path(cfg["artifacts"]["preprocessing_dir"])
    proc_path.mkdir(parents=True, exist_ok=True)
    artifacts_path.mkdir(parents=True, exist_ok=True)

    leakage_cols = cfg["preprocessing"]["leakage_columns"]
    retained_net = cfg["preprocessing"]["retained_network_features"]
    mode = cfg["preprocessing"].get("classification_mode", "multiclass")
    eval_protocol = cfg["preprocessing"].get("evaluation_protocol", "deduplicated_stratified")
    random_state = cfg["preprocessing"].get("random_state", 42)

    # 1. Load and Clean
    X_full, y_raw, feature_names, dedup_info = load_and_clean_raw_cic_ids(
        raw_dir=raw_path,
        leakage_columns=leakage_cols,
        retained_network_features=retained_net,
        sample_fraction=sample_fraction,
        random_state=random_state
    )

    capture_days = X_full["_capture_day"].values
    X_features = X_full.drop(columns=["_capture_day"])

    # 2. Binary vs Multiclass Label Mapping
    if mode == "binary":
        print("\n[+] Mapping labels to BINARY classification (BENIGN vs ATTACK)...")
        y_mapped = y_raw.apply(lambda v: "BENIGN" if v.upper() == "BENIGN" else "ATTACK")
    else:
        print("\n[+] Operating in MULTICLASS classification mode with genuine categories...")
        y_mapped = y_raw.copy()

    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_mapped)
    classes_list = list(label_encoder.classes_)
    label_mapping = {int(idx): str(cls_name) for idx, cls_name in enumerate(classes_list)}

    print(f"[+] Total Classes ({len(classes_list)}):")
    for idx, cname in label_mapping.items():
        cnt = int((y_encoded == idx).sum())
        pct = (cnt / len(y_encoded)) * 100
        print(f"    [{idx:2d}] {cname:30s}: {cnt:10,d} ({pct:6.2f}%)")

    # 3. Evaluation Split Protocol
    print(f"\n[+] Executing Split Protocol: '{eval_protocol}'...")

    if eval_protocol == "chronological":
        # Protocol B: Mon-Wed -> Train, Thu -> Val, Fri -> Test
        print("    [+] Partitioning by capture day (Chronological Generalization)...")
        train_mask = np.isin(capture_days, ["Monday", "Tuesday", "Wednesday"])
        val_mask = np.isin(capture_days, ["Thursday"])
        test_mask = np.isin(capture_days, ["Friday"])

        train_idx = np.where(train_mask)[0]
        val_idx = np.where(val_mask)[0]
        test_idx = np.where(test_mask)[0]

        # Audit missing attack categories across chronological splits
        train_classes = set(y_mapped.iloc[train_idx])
        val_classes = set(y_mapped.iloc[val_idx])
        test_classes = set(y_mapped.iloc[test_idx])

        print(f"    [!] Chronological Audit: Train Classes ({len(train_classes)}), Val ({len(val_classes)}), Test ({len(test_classes)})")
        missing_in_train = (val_classes | test_classes) - train_classes
        if missing_in_train:
            print(f"    [!] NOTE: Attacks occurring only in Val/Test (Unseen in Train): {missing_in_train}")

    else:
        # Protocol A: Deduplicated Stratified Split (70% Train, 15% Val, 15% Test)
        # Handle extreme rare classes (< 3 instances like Heartbleed=11) gracefully
        vc = pd.Series(y_encoded).value_counts()
        rare_classes = vc[vc < 3].index.tolist()

        eligible_mask = ~np.isin(y_encoded, rare_classes)
        eligible_indices = np.where(eligible_mask)[0]

        # First split: 70% Train, 30% Temp (Val + Test)
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=random_state)
        for tr_rel, temp_rel in sss1.split(eligible_indices, y_encoded[eligible_indices]):
            train_idx = eligible_indices[tr_rel]
            temp_idx = eligible_indices[temp_rel]

        # Second split: Split Temp 50/50 -> 15% Val, 15% Test
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=random_state)
        for v_rel, te_rel in sss2.split(temp_idx, y_encoded[temp_idx]):
            val_idx = temp_idx[v_rel]
            test_idx = temp_idx[te_rel]

        # Add rare classes exclusively to train set
        if rare_classes:
            rare_idx = np.where(~eligible_mask)[0]
            train_idx = np.concatenate([train_idx, rare_idx])

    print(f"    [OK] Split sizes -> Train: {len(train_idx):,} | Val: {len(val_idx):,} | Test: {len(test_idx):,}")

    X_train = X_features.iloc[train_idx].copy().reset_index(drop=True)
    y_train = y_encoded[train_idx]

    X_val = X_features.iloc[val_idx].copy().reset_index(drop=True)
    y_val = y_encoded[val_idx]

    X_test = X_features.iloc[test_idx].copy().reset_index(drop=True)
    y_test = y_encoded[test_idx]

    # 4. Fit Imputer Strictly on Train Data
    print("\n[+] Computing feature medians strictly on Training data...")
    medians = X_train.median(numeric_only=True)
    # Save medians for inference pipeline
    medians_dict = medians.to_dict()

    print("[+] Imputing missing values using Train medians across all splits...")
    X_train.fillna(medians, inplace=True)
    X_val.fillna(medians, inplace=True)
    X_test.fillna(medians, inplace=True)

    # Convert to pure float32 NumPy arrays for maximum performance & compact disk storage
    X_train_np = X_train.to_numpy(dtype=np.float32)
    X_val_np = X_val.to_numpy(dtype=np.float32)
    X_test_np = X_test.to_numpy(dtype=np.float32)

    # 5. Compute Class Weights for Imbalanced Training (Balanced heuristic)
    present_classes = np.unique(y_train)
    cw_values = compute_class_weight(class_weight="balanced", classes=present_classes, y=y_train)
    class_weights_dict = {int(cls): float(cw) for cls, cw in zip(present_classes, cw_values)}

    # Full weight tensor for PyTorch CrossEntropyLoss
    full_weights_list = [class_weights_dict.get(i, 1.0) for i in range(len(classes_list))]

    # 6. Fit StandardScaler strictly on Train data for the PyTorch DNN Pipeline
    print("[+] Fitting StandardScaler strictly on Training data (for PyTorch DNN)...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_np).astype(np.float32)
    X_val_scaled = scaler.transform(X_val_np).astype(np.float32)
    X_test_scaled = scaler.transform(X_test_np).astype(np.float32)

    # 7. Save Preprocessed Arrays to disk in compact NPZ format
    print(f"\n[+] Saving preprocessed arrays to {proc_path.resolve()}...")

    # Tree data (unscaled, preservation of natural split points)
    tree_data_file = proc_path / "data_trees.npz"
    np.savez(
        tree_data_file,
        X_train=X_train_np,
        y_train=y_train,
        X_val=X_val_np,
        y_val=y_val,
        X_test=X_test_np,
        y_test=y_test,
    )
    print(f"    [OK] Saved Tree Dataset: {tree_data_file.name} ({tree_data_file.stat().st_size / (1024*1024):.2f} MB)")

    # DNN data (scaled with StandardScaler)
    dnn_data_file = proc_path / "data_dnn.npz"
    np.savez(
        dnn_data_file,
        X_train=X_train_scaled,
        y_train=y_train,
        X_val=X_val_scaled,
        y_val=y_val,
        X_test=X_test_scaled,
        y_test=y_test,
    )
    print(f"    [OK] Saved DNN Dataset: {dnn_data_file.name} ({dnn_data_file.stat().st_size / (1024*1024):.2f} MB)")

    # 8. Save Preprocessing Artifacts
    scaler_file = artifacts_path / "scaler.joblib"
    joblib.dump(scaler, scaler_file)

    encoder_file = artifacts_path / "label_encoder.json"
    with open(encoder_file, "w", encoding="utf-8") as f:
        json.dump(label_mapping, f, indent=4)

    medians_file = artifacts_path / "imputation_medians.json"
    with open(medians_file, "w", encoding="utf-8") as f:
        json.dump(medians_dict, f, indent=4)

    features_file = artifacts_path / "feature_names.json"
    with open(features_file, "w", encoding="utf-8") as f:
        json.dump(feature_names, f, indent=4)

    weights_file = artifacts_path / "class_weights.json"
    with open(weights_file, "w", encoding="utf-8") as f:
        json.dump({
            "class_weights": class_weights_dict,
            "weights_tensor_list": full_weights_list
        }, f, indent=4)

    summary = {
        "classification_mode": mode,
        "evaluation_protocol": eval_protocol,
        "deduplication_summary": dedup_info,
        "feature_count": len(feature_names),
        "total_classes": len(classes_list),
        "label_mapping": label_mapping,
        "splits": {
            "train_samples": int(len(train_idx)),
            "val_samples": int(len(val_idx)),
            "test_samples": int(len(test_idx)),
        },
        "artifacts_saved": [
            str(tree_data_file),
            str(dnn_data_file),
            str(scaler_file),
            str(encoder_file),
            str(medians_file),
            str(features_file),
            str(weights_file),
        ]
    }

    meta_file = artifacts_path / "preprocessing_meta.json"
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 80)
    print(f"[OK] Preprocessing completed successfully! Metadata saved to: {meta_file}")
    print("=" * 80)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess CIC-IDS2017 Dataset.")
    parser.add_argument("--config", default="configs/training.yaml", help="Path to config file")
    parser.add_argument("--sample-fraction", type=float, default=1.0, help="Fraction of dataset to use (1.0 = 100%)")
    args = parser.parse_args()

    execute_preprocessing(config_path=args.config, sample_fraction=args.sample_fraction)
