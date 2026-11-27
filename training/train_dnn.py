"""
Model 4: GPU-Accelerated Deep Neural Network (MLP)
Project: AI Cyber Defense: Intrusion Detection & Autonomous Response
Hardware: NVIDIA GeForce RTX 3050 (4GB VRAM)

Architecture:
- Input: 70 features (actual count from CIC-IDS2017)
- Layer 1: Linear(70, 256) + ReLU + BatchNorm1d + Dropout(0.3)
- Layer 2: Linear(256, 128) + ReLU + BatchNorm1d + Dropout(0.3)
- Layer 3: Linear(128, 64) + ReLU + Dropout(0.2)
- Output: Linear(64, 15 classes)

Training Engine:
- Device: CUDA
- Optimizer: AdamW
- Loss: CrossEntropyLoss with balanced class weights
- Precision: Automatic Mixed Precision (torch.cuda.amp.autocast)
- Dynamic batch-based DataLoader (initial batch size 512, auto-backoff on OOM)
- Scheduler: ReduceLROnPlateau
- Early stopping & Best model checkpointing
"""

import os
import sys
import time
import json
import yaml
import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import classification_report, f1_score, accuracy_score, balanced_accuracy_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.diagnose_gpu import GPUMonitor


class IntrusionMLP(nn.Module):
    """Deep Multi-Layer Perceptron optimized for intrusion detection classification."""

    def __init__(self, input_dim: int, num_classes: int, dropout_rates: list = [0.3, 0.3, 0.2]):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rates[0]),
        )
        self.block2 = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rates[1]),
        )
        self.block3 = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rates[2]),
        )
        self.head = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.head(x)


def create_dataloader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool = True) -> DataLoader:
    """Create a high-efficiency PyTorch DataLoader without copying entire dataset to GPU."""
    x_tensor = torch.from_numpy(X)
    y_tensor = torch.from_numpy(y).long()
    dataset = TensorDataset(x_tensor, y_tensor)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=torch.cuda.is_available(),
        num_workers=0,  # 0 ensures smooth Windows execution
    )


def train_dnn(config_path: str = "configs/training.yaml") -> Dict[str, Any]:
    print("=" * 80)
    print("MODEL 4: GPU-ACCELERATED DEEP NEURAL NETWORK (CIC-IDS2017)")
    print("=" * 80)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    proc_dir = Path(cfg["data"]["processed_dir"])
    models_dir = Path(cfg["artifacts"]["models_dir"])
    checkpoints_dir = Path(cfg["artifacts"]["checkpoints_dir"])
    metrics_dir = Path(cfg["artifacts"]["metrics_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    dnn_cfg = cfg["models"]["dnn"]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[+] Active PyTorch Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # 1. Load Preprocessed Scaled Data (StandardScaler fitted strictly on Train)
    data_file = proc_dir / "data_dnn.npz"
    if not data_file.exists():
        raise FileNotFoundError(f"DNN data not found at {data_file}. Run preprocess.py first.")

    print(f"[+] Loading scaled DNN data from {data_file.name}...")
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
    input_dim = X_train.shape[1]
    target_names = [label_mapping[str(i)] for i in range(num_classes)]

    # Load class weights tensor
    weights_path = Path(cfg["artifacts"]["preprocessing_dir"]) / "class_weights.json"
    with open(weights_path, "r", encoding="utf-8") as f:
        cw_data = json.load(f)
    weight_tensor = torch.tensor(cw_data["weights_tensor_list"], dtype=torch.float32, device=device)

    # 2. Build Model & Training Setup with Dynamic Batch Backoff
    batch_size = dnn_cfg["training"].get("batch_size", 512)
    max_epochs = dnn_cfg["training"].get("epochs", 30)
    patience = dnn_cfg["training"].get("early_stopping_patience", 8)

    model = IntrusionMLP(
        input_dim=input_dim,
        num_classes=num_classes,
        dropout_rates=dnn_cfg["architecture"].get("dropout_rates", [0.3, 0.3, 0.2]),
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=dnn_cfg["training"].get("initial_lr", 0.001),
        weight_decay=dnn_cfg["training"].get("weight_decay", 0.0001),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=dnn_cfg["training"].get("patience", 3)
    )
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    # Build DataLoaders
    print(f"[+] Initializing DataLoaders with mini-batch size {batch_size}...")
    train_loader = create_dataloader(X_train, y_train, batch_size=batch_size, shuffle=True)
    val_loader = create_dataloader(X_val, y_val, batch_size=batch_size * 2, shuffle=False)
    test_loader = create_dataloader(X_test, y_test, batch_size=batch_size * 2, shuffle=False)

    best_val_macro_f1 = 0.0
    best_epoch = 0
    epochs_no_improve = 0
    checkpoint_path = checkpoints_dir / "dnn_best_checkpoint.pt"

    # 3. Training Loop with OOM Protection
    print("\n[+] Starting PyTorch DNN Training with Mixed Precision...")
    t_train_start = time.time()

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        ep_t0 = time.time()

        try:
            for bx, by in train_loader:
                bx = bx.to(device, non_blocking=True)
                by = by.to(device, non_blocking=True)

                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    logits = model(bx)
                    loss = criterion(logits, by)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                total_loss += loss.item()
                n_batches += 1

        except torch.cuda.OutOfMemoryError:
            print(f"\n[!] CUDA Out of Memory detected at epoch {epoch}! Auto-reducing batch size...")
            GPUMonitor.clear_vram_cache()
            batch_size = max(64, batch_size // 2)
            print(f"[!] Resuming training with reduced batch size: {batch_size}")
            train_loader = create_dataloader(X_train, y_train, batch_size=batch_size, shuffle=True)
            continue

        train_loss = total_loss / max(1, n_batches)
        ep_time = time.time() - ep_t0

        # Validation Step
        model.eval()
        val_preds = []
        val_targets = []
        with torch.no_grad():
            for vx, vy in val_loader:
                vx = vx.to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    v_logits = model(vx)
                preds = torch.argmax(v_logits, dim=1).cpu().numpy()
                val_preds.extend(preds)
                val_targets.extend(vy.numpy())

        val_macro_f1 = f1_score(val_targets, val_preds, average="macro", zero_division=0)
        val_acc = accuracy_score(val_targets, val_preds)

        scheduler.step(val_macro_f1)
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:2d}/{max_epochs} [{ep_time:.1f}s] - "
            f"Loss: {train_loss:.4f} | Val Acc: {val_acc*100:.2f}% | Val Macro F1: {val_macro_f1:.4f} | LR: {current_lr:.6f}"
        )

        # Early Stopping & Checkpoint
        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_macro_f1": val_macro_f1,
                "input_dim": input_dim,
                "num_classes": num_classes,
            }, checkpoint_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"\n[+] Early stopping triggered at epoch {epoch}. Best Val Macro F1: {best_val_macro_f1:.4f} at epoch {best_epoch}.")
                break

    total_train_time = time.time() - t_train_start
    print(f"\n[OK] Training completed in {total_train_time:.2f}s.")

    # 4. Evaluate Best Checkpoint on Held-out Test Set
    print("\n[+] Loading best checkpoint for held-out test evaluation...")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    test_preds = []
    t_inf_start = time.time()
    with torch.no_grad():
        for tx, _ in test_loader:
            tx = tx.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                t_logits = model(tx)
            preds = torch.argmax(t_logits, dim=1).cpu().numpy()
            test_preds.extend(preds)

    inf_time = time.time() - t_inf_start
    test_preds = np.array(test_preds)
    throughput = len(X_test) / inf_time
    latency_ms_per_sample = (inf_time / len(X_test)) * 1000.0

    acc = accuracy_score(y_test, test_preds)
    bal_acc = balanced_accuracy_score(y_test, test_preds)
    macro_f1 = f1_score(y_test, test_preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_test, test_preds, average="weighted", zero_division=0)

    print(f"    -> Accuracy         : {acc * 100:.2f}%")
    print(f"    -> Balanced Accuracy: {bal_acc * 100:.2f}%")
    print(f"    -> Macro F1-Score   : {macro_f1:.4f}")
    print(f"    -> Weighted F1-Score: {weighted_f1:.4f}")
    print(f"    -> Inference Time   : {inf_time:.3f}s ({throughput:.1f} flows/sec | {latency_ms_per_sample:.4f} ms/flow)")

    clf_report = classification_report(
        y_test,
        test_preds,
        target_names=target_names,
        output_dict=True,
        zero_division=0
    )

    # 5. Save Final PyTorch Model
    final_model_path = models_dir / "dnn_model.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": input_dim,
        "num_classes": num_classes,
        "architecture": "MLP_256_128_64",
    }, final_model_path)
    print(f"\n[+] Saved final PyTorch model to: {final_model_path}")

    metrics = {
        "model_name": "Deep Neural Network (MLP)",
        "device": str(device),
        "best_epoch": int(best_epoch),
        "train_time_sec": round(total_train_time, 2),
        "inference_time_sec": round(inf_time, 4),
        "throughput_samples_per_sec": round(throughput, 1),
        "latency_ms_per_sample": round(latency_ms_per_sample, 4),
        "accuracy": round(float(acc), 4),
        "balanced_accuracy": round(float(bal_acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "classification_report": clf_report,
    }

    metrics_out = metrics_dir / "dnn_metrics.json"
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    print(f"[+] Saved evaluation metrics to: {metrics_out}")

    GPUMonitor.clear_vram_cache()
    return metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train PyTorch DNN for Intrusion Detection")
    parser.add_argument("--config", default="configs/training.yaml")
    args = parser.parse_args()
    train_dnn(args.config)

