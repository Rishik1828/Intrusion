"""
Phase 10: Live Inference Engine & FastAPI Production Service
Project: AI Cyber Defense: Intrusion Detection & Autonomous Response

This module:
1. Loads the deployed champion model from `artifacts/models/production_model/`.
2. Loads preprocessing transforms (label encoder, imputation medians, scaler if needed).
3. Optionally loads Isolation Forest for dual-layer detection (Category + Anomaly Score).
4. Computes per-prediction confidence, top influential features, and exact inference latency.
5. Provides both a reusable Python class `IntrusionPredictor` and a production FastAPI application.
"""

import os
import sys
from pathlib import Path

# Fix sandbox matplotlib cache dir
cache_dir = Path(".matplotlib_cache").resolve()
cache_dir.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(cache_dir)

import time
import json
import joblib
import numpy as np
from typing import Dict, List, Any, Optional
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.response_engine import assess_threat_specs


class NetworkFlowInput(BaseModel):
    """Pydantic schema for network flow feature vector."""
    features: Dict[str, float] = Field(
        ...,
        description="Key-value mapping of network flow features (e.g. Destination Port, Flow Duration, etc.)"
    )
    repeated_attempts: int = Field(1, description="Observed repeated connection attempts from source IP")
    requests_per_min: float = Field(1.0, description="Observed request rate (requests/min)")

    class Config:
        json_schema_extra = {
            "example": {
                "features": {
                    "Destination Port": 80.0,
                    "Flow Duration": 120500.0,
                    "Total Fwd Packets": 10.0,
                    "Total Backward Packets": 8.0,
                    "Total Length of Fwd Packets": 450.0,
                    "Total Length of Bwd Packets": 1200.0,
                }
            }
        }


class PredictionResponse(BaseModel):
    """Structured response schema matching the FastAPI dashboard specification."""
    status: str
    prediction: str
    is_malicious: bool
    confidence: float
    anomaly_score: Optional[float] = None
    inference_latency_ms: float
    top_contributing_features: List[Dict[str, Any]]
    model_version: str
    threat_probability: float
    attack_severity: str
    affected_service: str
    repeated_attempts: int
    requests_per_min: float
    behavioral_anomaly_pct: float
    behavioral_anomaly_label: str
    overall_risk_score: float
    risk_level: str
    recommended_response: str
    decision_explanation: str
    explainability_method: str


class IntrusionPredictor:
    """Thread-safe, sub-millisecond inference engine."""

    def __init__(self, prod_dir: str = "artifacts/models/production_model"):
        self.prod_dir = Path(prod_dir)
        if not self.prod_dir.exists():
            raise FileNotFoundError(f"Production model directory not found at {self.prod_dir.resolve()}")

        # 1. Load Manifest
        manifest_path = self.prod_dir / "production_manifest.json"
        with open(manifest_path, "r", encoding="utf-8") as f:
            self.manifest = json.load(f)

        self.model_name = self.manifest["selected_model"]
        self.version = self.manifest.get("version", "1.0.0")

        # 2. Load Label Mapping
        enc_path = self.prod_dir / "label_encoder.json"
        with open(enc_path, "r", encoding="utf-8") as f:
            self.label_mapping = {int(k): v for k, v in json.load(f).items()}

        # 3. Load Feature Names & Imputation Medians
        feat_path = self.prod_dir / "feature_names.json"
        with open(feat_path, "r", encoding="utf-8") as f:
            self.feature_names = json.load(f)

        med_path = self.prod_dir / "imputation_medians.json"
        with open(med_path, "r", encoding="utf-8") as f:
            self.medians = json.load(f)

        # 4. Load Scaler if present (e.g. for DNN)
        scaler_path = self.prod_dir / "scaler.joblib"
        self.scaler = joblib.load(scaler_path) if scaler_path.exists() else None

        # 5. Load Primary Model
        model_file = self.prod_dir / self.manifest["model_file"]
        print(f"[+] Initializing IntrusionPredictor with model '{self.model_name}' ({model_file.name})...")

        if "xgboost" in self.model_name.lower():
            import xgboost as xgb
            self.model = xgb.XGBClassifier()
            self.model.load_model(str(model_file))
            self.backend = "xgboost"
        elif "lightgbm" in self.model_name.lower():
            import lightgbm as lgb
            self.model = lgb.Booster(model_file=str(model_file))
            self.backend = "lightgbm"
        elif "catboost" in self.model_name.lower():
            import catboost as cb
            self.model = cb.CatBoostClassifier()
            self.model.load_model(str(model_file))
            self.backend = "catboost"
        elif "neural" in self.model_name.lower() or "dnn" in self.model_name.lower():
            import torch
            from training.train_dnn import IntrusionMLP
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            checkpoint = torch.load(model_file, map_location=self.device)
            self.model = IntrusionMLP(
                input_dim=checkpoint["input_dim"],
                num_classes=checkpoint["num_classes"]
            ).to(self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.eval()
            self.backend = "dnn"
        else:
            self.model = joblib.load(model_file)
            self.backend = "sklearn"

        # 6. Load Optional Isolation Forest
        iso_path = self.prod_dir / "isolation_forest.joblib"
        self.iso_model = joblib.load(iso_path) if iso_path.exists() else None
        print(f"[OK] Predictor ready. Features: {len(self.feature_names)} | Classes: {len(self.label_mapping)}")

    def _align_and_impute(self, raw_features: Dict[str, float]) -> np.ndarray:
        """Align input dictionary with exact training feature order and impute missing."""
        vec = np.zeros(len(self.feature_names), dtype=np.float32)
        for i, fname in enumerate(self.feature_names):
            if fname in raw_features:
                val = raw_features[fname]
                vec[i] = self.medians.get(fname, 0.0) if np.isinf(val) or np.isnan(val) else val
            else:
                vec[i] = self.medians.get(fname, 0.0)
        return vec.reshape(1, -1)

    def predict_flow(
        self,
        raw_features: Dict[str, float],
        repeated_attempts: int = 1,
        requests_per_min: float = 1.0,
    ) -> Dict[str, Any]:
        """Perform sub-millisecond intrusion detection inference with TreeSHAP & risk assessment."""
        t0 = time.time()
        X_vec = self._align_and_impute(raw_features)

        # Compute Anomaly Score if Isolation Forest is loaded
        anomaly_score = None
        if self.iso_model:
            score = self.iso_model.score_samples(X_vec)[0]
            anomaly_score = round(float(-score), 4)

        # Primary Model Prediction
        shap_vals = None
        explain_method = "Median Deviation"
        if self.backend == "xgboost":
            probs = self.model.predict_proba(X_vec)[0]
            pred_idx = int(np.argmax(probs))
            conf = float(probs[pred_idx])
        elif self.backend == "lightgbm":
            probs = self.model.predict(X_vec)[0]
            pred_idx = int(np.argmax(probs))
            conf = float(probs[pred_idx])
            try:
                n_feat = len(self.feature_names)
                n_cls = len(probs)
                contrib = self.model.predict(X_vec, pred_contrib=True)
                contrib_mat = np.asarray(contrib).reshape(n_cls, n_feat + 1)
                shap_vals = contrib_mat[pred_idx, :n_feat]
                explain_method = "LightGBM TreeSHAP"
            except Exception:
                shap_vals = None
        elif self.backend == "catboost":
            probs = self.model.predict_proba(X_vec)[0]
            pred_idx = int(np.argmax(probs))
            conf = float(probs[pred_idx])
        elif self.backend == "dnn":
            import torch
            X_scaled = self.scaler.transform(X_vec).astype(np.float32) if self.scaler else X_vec
            tensor_x = torch.from_numpy(X_scaled).to(self.device)
            with torch.no_grad():
                logits = self.model(tensor_x)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            pred_idx = int(np.argmax(probs))
            conf = float(probs[pred_idx])
        else:
            probs = self.model.predict_proba(X_vec)[0]
            pred_idx = int(np.argmax(probs))
            conf = float(probs[pred_idx])

        latency_ms = (time.time() - t0) * 1000.0
        label_str = self.label_mapping.get(pred_idx, "UNKNOWN")
        is_attack = (label_str.upper() != "BENIGN")

        # Top contributing features ranked by TreeSHAP (when available) or deviation from median
        deviations = np.abs(X_vec[0] - np.array([self.medians.get(fn, 0.0) for fn in self.feature_names]))
        rank_scores = np.abs(shap_vals) if shap_vals is not None else deviations
        top_feat_idx = np.argsort(rank_scores)[::-1][:5]
        top_contributions = [
            {
                "feature": self.feature_names[idx],
                "value": round(float(X_vec[0, idx]), 4),
                "relative_deviation": round(float(deviations[idx]), 2),
                "shap_value": round(float(shap_vals[idx]), 4) if shap_vals is not None else None,
            }
            for idx in top_feat_idx
        ]

        dest_port = float(raw_features.get("Destination Port", self.medians.get("Destination Port", 80.0)))
        risk_specs = assess_threat_specs(
            prediction=label_str,
            is_malicious=is_attack,
            confidence=conf,
            anomaly_score=anomaly_score,
            dest_port=dest_port,
            top_features=top_contributions,
            repeated_attempts=repeated_attempts,
            requests_per_min=requests_per_min,
        )

        return {
            "status": "success",
            "prediction": label_str,
            "is_malicious": is_attack,
            "confidence": round(conf, 4),
            "anomaly_score": anomaly_score,
            "inference_latency_ms": round(latency_ms, 3),
            "top_contributing_features": top_contributions,
            "model_version": self.version,
            "explainability_method": explain_method,
            **risk_specs,
        }


# ==============================================================================
# FastAPI Application Endpoint Definition
# ==============================================================================
app = FastAPI(
    title="AI Cyber Defense: Intrusion Detection & Autonomous Response API",
    description="Real-time GPU-accelerated network flow inspection and classification service.",
    version="1.0.0"
)

# Global predictor instance
PREDICTOR: Optional[IntrusionPredictor] = None


@app.on_event("startup")
def startup_event():
    global PREDICTOR
    try:
        PREDICTOR = IntrusionPredictor()
    except Exception as e:
        print(f"[!] Warning on startup: {e}")


@app.get("/", response_class=HTMLResponse)
def dashboard_view():
    """Interactive SOC Cyber Defense Dashboard."""
    return """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Cyber Defense | Intrusion Detection & Autonomous Response</title>
    <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg: #0b0f19;
            --surface: #111827;
            --surface-border: #1f2937;
            --primary: #3b82f6;
            --primary-hover: #2563eb;
            --success: #10b981;
            --danger: #ef4444;
            --warning: #f59e0b;
            --text-main: #f9fafb;
            --text-muted: #9ca3af;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: 'Inter', -apple-system, sans-serif;
            background-color: var(--bg);
            color: var(--text-main);
            min-height: 100vh;
            padding: 24px;
        }
        .header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid var(--surface-border);
            padding-bottom: 20px;
            margin-bottom: 24px;
        }
        .title-group h1 {
            font-size: 22px;
            font-weight: 700;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .badge-live {
            background: rgba(16, 185, 129, 0.15);
            color: var(--success);
            border: 1px solid rgba(16, 185, 129, 0.3);
            font-size: 12px;
            padding: 3px 10px;
            border-radius: 9999px;
            font-family: 'JetBrains Mono', monospace;
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }
        .badge-live::before {
            content: '';
            width: 7px;
            height: 7px;
            background: var(--success);
            border-radius: 50%;
            box-shadow: 0 0 8px var(--success);
        }
        .api-link {
            color: var(--primary);
            text-decoration: none;
            font-family: 'JetBrains Mono', monospace;
            font-size: 13px;
            padding: 8px 14px;
            border: 1px solid rgba(59, 130, 246, 0.3);
            border-radius: 6px;
            transition: all 0.2s;
        }
        .api-link:hover {
            background: rgba(59, 130, 246, 0.1);
        }
        .grid-stats {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 16px;
            margin-bottom: 24px;
        }
        .card-stat {
            background: var(--surface);
            border: 1px solid var(--surface-border);
            border-radius: 10px;
            padding: 16px 20px;
        }
        .card-stat .label {
            font-size: 12px;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 6px;
        }
        .card-stat .val {
            font-size: 22px;
            font-weight: 700;
            font-family: 'JetBrains Mono', monospace;
        }
        .main-layout {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 24px;
        }
        @media (max-width: 900px) {
            .main-layout { grid-template-columns: 1fr; }
        }
        .panel {
            background: var(--surface);
            border: 1px solid var(--surface-border);
            border-radius: 12px;
            padding: 24px;
        }
        .panel-header {
            font-size: 16px;
            font-weight: 600;
            margin-bottom: 16px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .presets-bar {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 16px;
        }
        .btn-preset {
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.1);
            color: var(--text-main);
            padding: 6px 12px;
            font-size: 12px;
            border-radius: 6px;
            cursor: pointer;
            transition: all 0.15s;
        }
        .btn-preset:hover {
            background: rgba(59, 130, 246, 0.2);
            border-color: var(--primary);
        }
        .editor-container {
            position: relative;
            margin-bottom: 16px;
        }
        textarea {
            width: 100%;
            height: 280px;
            background: #070a13;
            border: 1px solid var(--surface-border);
            border-radius: 8px;
            padding: 14px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 13px;
            color: #38bdf8;
            resize: vertical;
            outline: none;
        }
        textarea:focus {
            border-color: var(--primary);
        }
        .btn-submit {
            background: var(--primary);
            color: white;
            border: none;
            width: 100%;
            padding: 12px 20px;
            font-size: 14px;
            font-weight: 600;
            border-radius: 8px;
            cursor: pointer;
            transition: all 0.2s;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
        }
        .btn-submit:hover {
            background: var(--primary-hover);
        }
        .result-box {
            background: #070a13;
            border: 1px solid var(--surface-border);
            border-radius: 10px;
            padding: 20px;
            min-height: 280px;
            display: flex;
            flex-direction: column;
            justify-content: center;
        }
        .status-hero {
            display: flex;
            align-items: center;
            gap: 16px;
            margin-bottom: 20px;
            padding-bottom: 16px;
            border-bottom: 1px solid var(--surface-border);
        }
        .verdict-badge {
            font-size: 16px;
            font-weight: 700;
            padding: 8px 16px;
            border-radius: 8px;
            font-family: 'JetBrains Mono', monospace;
            display: inline-flex;
            align-items: center;
            gap: 8px;
        }
        .verdict-safe {
            background: rgba(16, 185, 129, 0.15);
            color: var(--success);
            border: 1px solid rgba(16, 185, 129, 0.4);
        }
        .verdict-malicious {
            background: rgba(239, 68, 68, 0.15);
            color: var(--danger);
            border: 1px solid rgba(239, 68, 68, 0.4);
        }
        .metrics-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 12px;
            margin-bottom: 16px;
        }
        .metric-cell {
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.06);
            border-radius: 6px;
            padding: 10px 14px;
        }
        .metric-cell .k { font-size: 11px; color: var(--text-muted); text-transform: uppercase; }
        .metric-cell .v { font-size: 16px; font-weight: 600; font-family: 'JetBrains Mono', monospace; margin-top: 4px; }
        .feat-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 12px;
            margin-top: 10px;
        }
        .feat-table th {
            text-align: left;
            color: var(--text-muted);
            padding: 6px 8px;
            border-bottom: 1px solid var(--surface-border);
        }
        .feat-table td {
            padding: 6px 8px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.03);
            font-family: 'JetBrains Mono', monospace;
        }
    </style>
</head>
<body>
    <div class="header">
        <div class="title-group">
            <h1>🛡️ AI Cyber Defense Engine</h1>
            <span class="badge-live">ONLINE • LIGHTGBM CHAMPION</span>
        </div>
        <a class="api-link" href="/docs" target="_blank">Interactive Swagger Docs ↗</a>
    </div>

    <div class="grid-stats">
        <div class="card-stat">
            <div class="label">Champion Model</div>
            <div class="val" style="color: #60a5fa;">LightGBM</div>
        </div>
        <div class="card-stat">
            <div class="label">Macro F1-Score</div>
            <div class="val" style="color: #34d399;">0.9154</div>
        </div>
        <div class="card-stat">
            <div class="label">Test Accuracy</div>
            <div class="val" style="color: #a78bfa;">99.87%</div>
        </div>
        <div class="card-stat">
            <div class="label">Monitored Classes</div>
            <div class="val" style="color: #f472b6;">15 Attack Types</div>
        </div>
        <div class="card-stat">
            <div class="label">Anomaly Detector</div>
            <div class="val" style="color: #fbbf24;">Isolation Forest</div>
        </div>
    </div>

    <div class="main-layout">
        <!-- Input Panel -->
        <div class="panel">
            <div class="panel-header">
                <span>Network Flow Feature Vector</span>
            </div>
            <div class="presets-bar">
                <button class="btn-preset" onclick="loadPreset('benign')">Load Normal HTTP</button>
                <button class="btn-preset" onclick="loadPreset('ddos')">Load DDoS Flood</button>
                <button class="btn-preset" onclick="loadPreset('hulk')">Load DoS Hulk</button>
                <button class="btn-preset" onclick="loadPreset('portscan')">Load PortScan</button>
                <button class="btn-preset" onclick="loadPreset('ssh')">Load SSH-Patator</button>
                <button class="btn-preset" onclick="loadPreset('sqli')">Load SQL Injection</button>
            </div>
            <div class="editor-container">
                <textarea id="flowJson" spellcheck="false"></textarea>
            </div>
            <button class="btn-submit" onclick="analyzeFlow()">
                <span>⚡ Inspect Network Flow</span>
            </button>
        </div>

        <!-- Result Panel -->
        <div class="panel">
            <div class="panel-header">
                <span>Real-Time Defense Verdict</span>
                <span id="latencyBadge" style="font-size: 12px; color: var(--text-muted); font-family: 'JetBrains Mono';">Ready</span>
            </div>
            <div class="result-box" id="resultContainer">
                <div style="text-align: center; color: var(--text-muted);">
                    Select a preset scenario on the left and click <b>Inspect Network Flow</b> to evaluate.
                </div>
            </div>
        </div>
    </div>

    <script>
        const PRESETS = {
            "benign": {
                        "Destination Port": 443.0,
                        "Flow Duration": 5689929.0,
                        "Total Fwd Packets": 9.0,
                        "Total Backward Packets": 9.0,
                        "Total Length of Fwd Packets": 355.0,
                        "Total Length of Bwd Packets": 3009.0,
                        "Fwd Packet Length Max": 198.0,
                        "Fwd Packet Length Mean": 39.4444,
                        "Fwd Packet Length Std": 72.4898,
                        "Bwd Packet Length Max": 1432.0,
                        "Bwd Packet Length Mean": 334.3333,
                        "Bwd Packet Length Std": 542.1063,
                        "Flow Bytes/s": 591.22,
                        "Flow Packets/s": 3.1635,
                        "Flow IAT Mean": 334701.7188,
                        "Flow IAT Std": 1339033.625,
                        "Flow IAT Max": 5530357.0,
                        "Flow IAT Min": 1.0,
                        "Fwd IAT Total": 5689929.0,
                        "Fwd IAT Mean": 711241.125,
                        "Fwd IAT Std": 1947370.375,
                        "Fwd IAT Max": 5530357.0,
                        "Fwd IAT Min": 48.0,
                        "Bwd IAT Total": 109035.0,
                        "Bwd IAT Mean": 13629.375,
                        "Bwd IAT Std": 24901.7969,
                        "Bwd IAT Max": 56118.0,
                        "Bwd IAT Min": 1.0,
                        "Fwd Header Length": 192.0,
                        "Bwd Header Length": 192.0,
                        "Fwd Packets/s": 1.5817,
                        "Bwd Packets/s": 1.5817,
                        "Max Packet Length": 1432.0,
                        "Packet Length Mean": 177.0526,
                        "Packet Length Std": 395.6344,
                        "Packet Length Variance": 156526.6094,
                        "PSH Flag Count": 1.0,
                        "Down/Up Ratio": 1.0,
                        "Average Packet Size": 186.8889,
                        "Avg Fwd Segment Size": 39.4444,
                        "Avg Bwd Segment Size": 334.3333,
                        "Fwd Header Length.1": 192.0,
                        "Subflow Fwd Packets": 9.0,
                        "Subflow Fwd Bytes": 355.0,
                        "Subflow Bwd Packets": 9.0,
                        "Subflow Bwd Bytes": 3009.0,
                        "Init_Win_bytes_forward": 8192.0,
                        "Init_Win_bytes_backward": 62.0,
                        "act_data_pkt_fwd": 3.0,
                        "min_seg_size_forward": 20.0,
                        "Active Mean": 159524.0,
                        "Active Max": 159524.0,
                        "Active Min": 159524.0,
                        "Idle Mean": 5530357.0,
                        "Idle Max": 5530357.0,
                        "Idle Min": 5530357.0
            },
            "ddos": {
                        "Destination Port": 80.0,
                        "Flow Duration": 99839.0,
                        "Total Fwd Packets": 3.0,
                        "Total Backward Packets": 6.0,
                        "Total Length of Fwd Packets": 26.0,
                        "Total Length of Bwd Packets": 11607.0,
                        "Fwd Packet Length Max": 20.0,
                        "Fwd Packet Length Mean": 8.6667,
                        "Fwd Packet Length Std": 10.2632,
                        "Bwd Packet Length Max": 5840.0,
                        "Bwd Packet Length Mean": 1934.5,
                        "Bwd Packet Length Std": 2538.9192,
                        "Flow Bytes/s": 116517.5938,
                        "Flow Packets/s": 90.1451,
                        "Flow IAT Mean": 12479.875,
                        "Flow IAT Std": 34926.0234,
                        "Flow IAT Max": 98916.0,
                        "Flow IAT Min": 3.0,
                        "Fwd IAT Total": 602.0,
                        "Fwd IAT Mean": 301.0,
                        "Fwd IAT Std": 420.0214,
                        "Fwd IAT Max": 598.0,
                        "Fwd IAT Min": 4.0,
                        "Bwd IAT Total": 99817.0,
                        "Bwd IAT Mean": 19963.4004,
                        "Bwd IAT Std": 44136.4883,
                        "Bwd IAT Max": 98916.0,
                        "Bwd IAT Min": 3.0,
                        "Fwd Header Length": 72.0,
                        "Bwd Header Length": 132.0,
                        "Fwd Packets/s": 30.0484,
                        "Bwd Packets/s": 60.0968,
                        "Max Packet Length": 5840.0,
                        "Packet Length Mean": 1163.3,
                        "Packet Length Std": 2138.3291,
                        "Packet Length Variance": 4572451.5,
                        "PSH Flag Count": 1.0,
                        "Down/Up Ratio": 2.0,
                        "Average Packet Size": 1292.5555,
                        "Avg Fwd Segment Size": 8.6667,
                        "Avg Bwd Segment Size": 1934.5,
                        "Fwd Header Length.1": 72.0,
                        "Subflow Fwd Packets": 3.0,
                        "Subflow Fwd Bytes": 26.0,
                        "Subflow Bwd Packets": 6.0,
                        "Subflow Bwd Bytes": 11607.0,
                        "Init_Win_bytes_forward": 8192.0,
                        "Init_Win_bytes_backward": 229.0,
                        "act_data_pkt_fwd": 2.0,
                        "min_seg_size_forward": 20.0
            },
            "portscan": {
                        "Destination Port": 4567.0,
                        "Flow Duration": 16.0,
                        "Total Fwd Packets": 1.0,
                        "Total Backward Packets": 1.0,
                        "Total Length of Fwd Packets": 2.0,
                        "Total Length of Bwd Packets": 6.0,
                        "Fwd Packet Length Max": 2.0,
                        "Fwd Packet Length Min": 2.0,
                        "Fwd Packet Length Mean": 2.0,
                        "Bwd Packet Length Max": 6.0,
                        "Bwd Packet Length Min": 6.0,
                        "Bwd Packet Length Mean": 6.0,
                        "Flow Bytes/s": 500000.0,
                        "Flow Packets/s": 125000.0,
                        "Flow IAT Mean": 16.0,
                        "Flow IAT Max": 16.0,
                        "Flow IAT Min": 16.0,
                        "Fwd Header Length": 24.0,
                        "Bwd Header Length": 20.0,
                        "Fwd Packets/s": 62500.0,
                        "Bwd Packets/s": 62500.0,
                        "Min Packet Length": 2.0,
                        "Max Packet Length": 6.0,
                        "Packet Length Mean": 3.3333,
                        "Packet Length Std": 2.3094,
                        "Packet Length Variance": 5.3333,
                        "PSH Flag Count": 1.0,
                        "Down/Up Ratio": 1.0,
                        "Average Packet Size": 5.0,
                        "Avg Fwd Segment Size": 2.0,
                        "Avg Bwd Segment Size": 6.0,
                        "Fwd Header Length.1": 24.0,
                        "Subflow Fwd Packets": 1.0,
                        "Subflow Fwd Bytes": 2.0,
                        "Subflow Bwd Packets": 1.0,
                        "Subflow Bwd Bytes": 6.0,
                        "Init_Win_bytes_forward": 1024.0,
                        "min_seg_size_forward": 24.0
            },
            "ssh": {
                        "Destination Port": 22.0,
                        "Flow Duration": 11469964.0,
                        "Total Fwd Packets": 21.0,
                        "Total Backward Packets": 32.0,
                        "Total Length of Fwd Packets": 2008.0,
                        "Total Length of Bwd Packets": 2745.0,
                        "Fwd Packet Length Max": 640.0,
                        "Fwd Packet Length Mean": 95.619,
                        "Fwd Packet Length Std": 140.0452,
                        "Bwd Packet Length Max": 976.0,
                        "Bwd Packet Length Mean": 85.7812,
                        "Bwd Packet Length Std": 220.2406,
                        "Flow Bytes/s": 414.3867,
                        "Flow Packets/s": 4.6208,
                        "Flow IAT Mean": 220576.2344,
                        "Flow IAT Std": 604867.3125,
                        "Flow IAT Max": 2460145.0,
                        "Flow IAT Min": 4.0,
                        "Fwd IAT Total": 10200000.0,
                        "Fwd IAT Mean": 510713.0938,
                        "Fwd IAT Std": 905806.25,
                        "Fwd IAT Max": 2504560.0,
                        "Fwd IAT Min": 580.0,
                        "Bwd IAT Total": 11500000.0,
                        "Bwd IAT Mean": 369995.8125,
                        "Bwd IAT Std": 751673.3125,
                        "Bwd IAT Max": 2460145.0,
                        "Bwd IAT Min": 4.0,
                        "Fwd Header Length": 680.0,
                        "Bwd Header Length": 1032.0,
                        "Fwd Packets/s": 1.8309,
                        "Bwd Packets/s": 2.7899,
                        "Max Packet Length": 976.0,
                        "Packet Length Mean": 88.0185,
                        "Packet Length Std": 189.5903,
                        "Packet Length Variance": 35944.4727,
                        "PSH Flag Count": 1.0,
                        "Down/Up Ratio": 1.0,
                        "Average Packet Size": 89.6792,
                        "Avg Fwd Segment Size": 95.619,
                        "Avg Bwd Segment Size": 85.7812,
                        "Fwd Header Length.1": 680.0,
                        "Subflow Fwd Packets": 21.0,
                        "Subflow Fwd Bytes": 2008.0,
                        "Subflow Bwd Packets": 32.0,
                        "Subflow Bwd Bytes": 2745.0,
                        "Init_Win_bytes_forward": 29200.0,
                        "Init_Win_bytes_backward": 247.0,
                        "act_data_pkt_fwd": 16.0,
                        "min_seg_size_forward": 32.0
            },
            "sqli": {
                        "Destination Port": 80.0,
                        "Flow Duration": 43.0,
                        "Total Fwd Packets": 1.0,
                        "Total Backward Packets": 1.0,
                        "Flow Packets/s": 46511.6289,
                        "Flow IAT Mean": 43.0,
                        "Flow IAT Max": 43.0,
                        "Flow IAT Min": 43.0,
                        "Fwd Header Length": 32.0,
                        "Bwd Header Length": 32.0,
                        "Fwd Packets/s": 23255.8145,
                        "Bwd Packets/s": 23255.8145,
                        "ACK Flag Count": 1.0,
                        "URG Flag Count": 1.0,
                        "Down/Up Ratio": 1.0,
                        "Fwd Header Length.1": 32.0,
                        "Subflow Fwd Packets": 1.0,
                        "Subflow Bwd Packets": 1.0,
                        "Init_Win_bytes_forward": 258.0,
                        "Init_Win_bytes_backward": 235.0,
                        "min_seg_size_forward": 32.0
            },
            "hulk": {
                        "Destination Port": 80.0,
                        "Flow Duration": 84593032.0,
                        "Total Fwd Packets": 8.0,
                        "Total Backward Packets": 6.0,
                        "Total Length of Fwd Packets": 380.0,
                        "Total Length of Bwd Packets": 11595.0,
                        "Fwd Packet Length Max": 380.0,
                        "Fwd Packet Length Mean": 47.5,
                        "Fwd Packet Length Std": 134.3503,
                        "Bwd Packet Length Max": 5792.0,
                        "Bwd Packet Length Mean": 1932.5,
                        "Bwd Packet Length Std": 2181.0083,
                        "Flow Bytes/s": 141.5601,
                        "Flow Packets/s": 0.1655,
                        "Flow IAT Mean": 6507156.5,
                        "Flow IAT Std": 23400000.0,
                        "Flow IAT Max": 84400000.0,
                        "Flow IAT Min": 1.0,
                        "Fwd IAT Total": 84500000.0,
                        "Fwd IAT Mean": 12100000.0,
                        "Fwd IAT Std": 31900000.0,
                        "Fwd IAT Max": 84400000.0,
                        "Fwd IAT Min": 1.0,
                        "Bwd IAT Total": 144445.0,
                        "Bwd IAT Mean": 28889.0,
                        "Bwd IAT Std": 52925.8125,
                        "Bwd IAT Max": 122013.0,
                        "Bwd IAT Min": 47.0,
                        "Fwd Header Length": 264.0,
                        "Bwd Header Length": 200.0,
                        "Fwd Packets/s": 0.0946,
                        "Bwd Packets/s": 0.0709,
                        "Max Packet Length": 5792.0,
                        "Packet Length Mean": 798.3333,
                        "Packet Length Std": 1620.7511,
                        "Packet Length Variance": 2626834.25,
                        "ACK Flag Count": 1.0,
                        "Average Packet Size": 855.3571,
                        "Avg Fwd Segment Size": 47.5,
                        "Avg Bwd Segment Size": 1932.5,
                        "Fwd Header Length.1": 264.0,
                        "Subflow Fwd Packets": 8.0,
                        "Subflow Fwd Bytes": 380.0,
                        "Subflow Bwd Packets": 6.0,
                        "Subflow Bwd Bytes": 11595.0,
                        "Init_Win_bytes_forward": 251.0,
                        "Init_Win_bytes_backward": 235.0,
                        "act_data_pkt_fwd": 1.0,
                        "min_seg_size_forward": 32.0,
                        "Active Mean": 990.0,
                        "Active Max": 990.0,
                        "Active Min": 990.0,
                        "Idle Mean": 84400000.0,
                        "Idle Max": 84400000.0,
                        "Idle Min": 84400000.0
            }
};

        function loadPreset(key) {
            document.getElementById('flowJson').value = JSON.stringify(PRESETS[key], null, 2);
        }

        async function analyzeFlow() {
            const raw = document.getElementById('flowJson').value.trim();
            if (!raw) {
                alert('Please load or enter flow features first.');
                return;
            }
            let features;
            try {
                features = JSON.parse(raw);
            } catch (err) {
                alert('Invalid JSON format: ' + err.message);
                return;
            }

            const container = document.getElementById('resultContainer');
            const latencyBadge = document.getElementById('latencyBadge');
            container.innerHTML = '<div style="text-align:center; color:#9ca3af;">⚡ Analyzing packet heuristics...</div>';

            try {
                const res = await fetch('/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ features: features })
                });

                if (!res.ok) {
                    const err = await res.json();
                    container.innerHTML = `<div style="color: #ef4444;">Error: ${err.detail || 'Prediction failed'}</div>`;
                    return;
                }

                const data = await res.json();
                latencyBadge.innerText = `Inference: ${data.inference_latency_ms} ms`;

                const isMal = data.is_malicious;
                const badgeClass = isMal ? 'verdict-malicious' : 'verdict-safe';
                const icon = isMal ? '🚨 MALICIOUS ATTACK' : '🛡️ BENIGN TRAFFIC';

                let featRows = '';
                if (data.top_contributing_features && data.top_contributing_features.length > 0) {
                    featRows = data.top_contributing_features.map(f => `
                        <tr>
                            <td style="color:#f3f4f6;">${f.feature}</td>
                            <td style="color:#38bdf8;">${f.value}</td>
                            <td style="color:#c084fc;">${f.shap_value !== null && f.shap_value !== undefined ? (f.shap_value >= 0 ? '+' : '') + f.shap_value : '—'}</td>
                            <td style="color:#9ca3af;">+${f.relative_deviation}</td>
                        </tr>
                    `).join('');
                }

                const riskColor = data.overall_risk_score >= 90 ? '#ef4444' :
                                  data.overall_risk_score >= 75 ? '#f97316' :
                                  data.overall_risk_score >= 55 ? '#f59e0b' :
                                  data.overall_risk_score >= 30 ? '#38bdf8' : '#10b981';

                container.innerHTML = `
                    <div class="status-hero" style="justify-content: space-between; flex-wrap: wrap;">
                        <div style="display:flex; align-items:center; gap:14px;">
                            <div class="verdict-badge ${badgeClass}">${icon}</div>
                            <div>
                                <div style="font-size: 12px; color: var(--text-muted);">CLASSIFICATION</div>
                                <div style="font-size: 18px; font-weight: 700; color: #fff;">${data.prediction}</div>
                            </div>
                        </div>
                        <div style="text-align:right;">
                            <div style="font-size: 11px; color: var(--text-muted);">AUTONOMOUS RESPONSE</div>
                            <div style="font-size: 15px; font-weight: 700; color: ${riskColor}; font-family: 'JetBrains Mono', monospace;">${data.recommended_response}</div>
                        </div>
                    </div>

                    <div style="background: rgba(59,130,246,0.08); border: 1px solid rgba(59,130,246,0.25); border-radius: 8px; padding: 12px 14px; margin-bottom: 16px; font-size: 13px; line-height: 1.5; color: #e5e7eb;">
                        <div style="font-size: 11px; font-weight: 700; color: #60a5fa; text-transform: uppercase; margin-bottom: 4px;">🧠 AI Decision Explanation (${data.explainability_method})</div>
                        ${data.decision_explanation}
                    </div>

                    <div class="metrics-grid">
                        <div class="metric-cell">
                            <div class="k">Threat Probability</div>
                            <div class="v" style="color: ${isMal ? '#f87171' : '#34d399'};">${data.threat_probability}%</div>
                        </div>
                        <div class="metric-cell">
                            <div class="k">Attack Severity</div>
                            <div class="v" style="color: ${riskColor};">${data.attack_severity}</div>
                        </div>
                        <div class="metric-cell">
                            <div class="k">Affected Service</div>
                            <div class="v" style="color: #38bdf8; font-size: 13px;">${data.affected_service}</div>
                        </div>
                        <div class="metric-cell">
                            <div class="k">Repeated Attempts</div>
                            <div class="v" style="color: #e5e7eb;">${data.repeated_attempts} (${data.requests_per_min}/min)</div>
                        </div>
                        <div class="metric-cell">
                            <div class="k">Behavioral Anomaly</div>
                            <div class="v" style="color: #fbbf24;">${data.behavioral_anomaly_pct}% (${data.behavioral_anomaly_label})</div>
                        </div>
                        <div class="metric-cell">
                            <div class="k">Overall Risk Score</div>
                            <div class="v" style="color: ${riskColor};">${data.overall_risk_score}% (${data.risk_level})</div>
                        </div>
                    </div>

                    <div style="font-size: 12px; font-weight: 600; color: var(--text-muted); margin-top: 10px;">TOP CONTRIBUTING NETWORK FEATURES (${data.explainability_method})</div>
                    <table class="feat-table">
                        <thead>
                            <tr>
                                <th>Feature</th>
                                <th>Input Value</th>
                                <th>SHAP Impact</th>
                                <th>Deviation from Median</th>
                            </tr>
                        </thead>
                        <tbody>
                            ${featRows}
                        </tbody>
                    </table>
                `;
            } catch (err) {
                container.innerHTML = `<div style="color: #ef4444;">Connection Error: ${err.message}</div>`;
            }
        }

        // Initialize with default preset
        loadPreset('benign');

        // Poll Live Sensor Feed every 2 seconds
        async function refreshLiveFeed() {
            try {
                const res = await fetch('/live-feed');
                if (!res.ok) return;
                const data = await res.json();
                const tbody = document.getElementById('liveFeedBody');
                if (!tbody) return;
                if (!data.events || data.events.length === 0) {
                    tbody.innerHTML = '<tr><td colspan="7" style="color:#6b7280; text-align:center; padding:14px;">Waiting for live traffic from live_sensor.py...</td></tr>';
                    return;
                }
                tbody.innerHTML = data.events.slice(0, 15).map(ev => {
                    const isMal = ev.is_malicious;
                    const color = isMal ? '#ef4444' : '#10b981';
                    const risk = ev.overall_risk_score !== undefined && ev.overall_risk_score !== null ? `${ev.overall_risk_score}% (${ev.risk_level || ''})` : '—';
                    return `
                        <tr>
                            <td style="color:#9ca3af;">${ev.timestamp || ''}</td>
                            <td style="color:#38bdf8;">${ev.source || ''}</td>
                            <td style="color:#e5e7eb;">${ev.target_port || ''}</td>
                            <td style="color:${color}; font-weight:700;">${ev.prediction || ''}</td>
                            <td style="color:#fbbf24;">${ev.attack_severity || 'NONE'}</td>
                            <td style="color:${color};">${risk}</td>
                            <td style="color:#c084fc;">${ev.recommended_response || 'Monitor'}</td>
                        </tr>
                    `;
                }).join('');
            } catch (e) {}
        }
        refreshLiveFeed();
        setInterval(refreshLiveFeed, 2000);
    </script>
    <div class="panel" style="margin-top: 24px;">
        <div class="panel-header">
            <span>📡 Live Sensor Detections (Real-Time 2-PC Feed)</span>
            <span class="badge-live">AUTO-REFRESH 2s</span>
        </div>
        <table class="feat-table">
            <thead>
                <tr>
                    <th>Time</th>
                    <th>Source IP</th>
                    <th>Port</th>
                    <th>Verdict</th>
                    <th>Severity</th>
                    <th>Risk Score</th>
                    <th>Autonomous Action</th>
                </tr>
            </thead>
            <tbody id="liveFeedBody">
                <tr><td colspan="7" style="color:#6b7280; text-align:center; padding:14px;">Loading live feed...</td></tr>
            </tbody>
        </table>
    </div>
</body>
</html>
    """


@app.get("/live-feed")
def get_live_feed():
    """Return latest live sensor detections written by training/live_sensor.py."""
    feed_path = Path("artifacts/live_traffic_feed.json")
    if not feed_path.exists():
        return {"events": []}
    try:
        with open(feed_path, "r", encoding="utf-8") as f:
            events = json.load(f)
        return {"events": list(reversed(events))}
    except Exception:
        return {"events": []}


@app.get("/health")
def health_check():
    return {
        "status": "online",
        "service": "AI Cyber Defense IDS",
        "model_loaded": PREDICTOR is not None,
        "model_name": PREDICTOR.model_name if PREDICTOR else None,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_intrusion(payload: NetworkFlowInput):
    if PREDICTOR is None:
        raise HTTPException(status_code=503, detail="Prediction engine is not initialized or model package missing.")
    try:
        res = PREDICTOR.predict_flow(
            payload.features,
            repeated_attempts=payload.repeated_attempts,
            requests_per_min=payload.requests_per_min,
        )
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

