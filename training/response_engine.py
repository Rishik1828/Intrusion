"""
Autonomous Risk Scoring, Explainable AI (XAI), and Closed-Loop Response Engine.
Project: AI Cyber Defense: Intrusion Detection & Autonomous Response

Computes:
- Threat Probability (%)
- Attack Severity (NONE / MEDIUM / HIGH / CRITICAL)
- Affected Service (from Destination Port)
- Repeated Attempts & Request Rate (req/min)
- Behavioral Anomaly (% from Isolation Forest)
- Overall Risk Score (0-100%) & Risk Level
- Tiered Autonomous Response (<30 Monitor, 30-54 Monitor, 55-74 Alert, 75-89 Rate-limit/block, 90-94 Block source, 95+ Isolate affected host)
- Human-readable XAI Decision Explanation (using TreeSHAP / top feature deviations)
- Closed-Loop Post-Response Verification (Detect -> Respond -> Monitor Again -> Verify or Escalate)
"""

import time
import threading
from collections import defaultdict, deque
from typing import Dict, Any, List, Optional, Tuple


SERVICE_PORT_MAP: Dict[int, str] = {
    21: "FTP File Transfer (Port 21)",
    22: "SSH Remote Shell (Port 22)",
    23: "Telnet Service (Port 23)",
    25: "SMTP Mail Server (Port 25)",
    53: "DNS Resolver (Port 53)",
    80: "HTTP Web Server (Port 80)",
    110: "POP3 Mail (Port 110)",
    443: "HTTPS / TLS Web (Port 443)",
    3306: "MySQL Database (Port 3306)",
    4444: "C2 / Reverse Shell Channel (Port 4444)",
    8000: "IDS API / Web Service (Port 8000)",
    8080: "HTTP-Alt Web Proxy (Port 8080)",
    8888: "Alt Web Service (Port 8888)",
    9999: "Custom Application Service (Port 9999)",
}

ATTACK_SEVERITY_MAP: Dict[str, Tuple[str, float]] = {
    "BENIGN": ("NONE", 0.0),
    "PortScan": ("MEDIUM", 58.0),
    "FTP-Patator": ("HIGH", 78.0),
    "SSH-Patator": ("HIGH", 80.0),
    "Bot": ("HIGH", 82.0),
    "Web Attack Brute Force": ("HIGH", 80.0),
    "Web Attack XSS": ("HIGH", 78.0),
    "Web Attack Sql Injection": ("CRITICAL", 92.0),
    "DoS slowloris": ("CRITICAL", 88.0),
    "DoS Slowhttptest": ("CRITICAL", 88.0),
    "DoS GoldenEye": ("CRITICAL", 90.0),
    "DoS Hulk": ("CRITICAL", 92.0),
    "DDoS": ("CRITICAL", 94.0),
    "Infiltration": ("CRITICAL", 96.0),
    "Heartbleed": ("CRITICAL", 98.0),
}


def map_affected_service(dest_port: float) -> str:
    """Map destination port number to human-readable service name."""
    port_int = int(round(dest_port))
    return SERVICE_PORT_MAP.get(port_int, f"TCP Service (Port {port_int})")


def map_attack_severity(prediction: str, is_malicious: bool) -> Tuple[str, float]:
    """Return (severity_label, severity_weight_0_to_100) for a predicted class."""
    if not is_malicious:
        return ("NONE", 0.0)
    for key, val in ATTACK_SEVERITY_MAP.items():
        if key.lower() == prediction.lower():
            return val
    return ("HIGH", 78.0)


def compute_behavioral_anomaly_pct(anomaly_score: Optional[float]) -> Tuple[float, str]:
    """Convert Isolation Forest score (-score_samples) into 0-100% behavioral anomaly."""
    if anomaly_score is None:
        return (0.0, "Unknown")
    # In IsolationForest, normal flows cluster around 0.30-0.42; anomalies exceed 0.50-0.80+
    pct = max(0.0, min(100.0, ((anomaly_score - 0.34) / 0.42) * 100.0))
    pct = round(pct, 1)
    if pct < 30.0:
        label = "Normal"
    elif pct < 60.0:
        label = "Elevated"
    elif pct < 80.0:
        label = "High"
    else:
        label = "Severe"
    return (pct, label)


def determine_risk_tier(risk_score: float) -> Tuple[str, str]:
    """Map Overall Risk Score (0-100) to (Risk Level, Autonomous Response Action)."""
    if risk_score < 30.0:
        return ("LOW", "Monitor")
    if risk_score < 55.0:
        return ("GUARDED", "Monitor")
    if risk_score < 75.0:
        return ("ELEVATED", "Alert")
    if risk_score < 90.0:
        return ("HIGH", "Rate-limit/block")
    if risk_score < 95.0:
        return ("CRITICAL", "Block source")
    return ("SEVERE", "Isolate affected host")


def _feature_to_behavior_phrase(feature_name: str) -> str:
    """Translate technical CIC-IDS2017 feature names into plain-English behavioral concepts."""
    fn = feature_name.lower()
    if "destination port" in fn:
        return "destination-port behavior"
    if "packets/s" in fn or "bytes/s" in fn or "iat" in fn:
        return "connection frequency and packet rate"
    if "duration" in fn or "active" in fn or "idle" in fn:
        return "flow duration and timing"
    if "flag" in fn or "win_bytes" in fn or "seg_size" in fn:
        return "TCP flag and window characteristics"
    if "length" in fn or "packet size" in fn or "subflow" in fn or "data_pkt" in fn:
        return "packet size and payload volume"
    return "flow characteristics"


def build_decision_explanation(
    prediction: str,
    is_malicious: bool,
    risk_level: str,
    affected_service: str,
    top_features: List[Dict[str, Any]],
    repeated_attempts: int = 1,
    burst_rpm: float = 0.0,
) -> str:
    """Build a clear, human-readable XAI explanation of why the decision was made."""
    phrases: List[str] = []
    for item in top_features[:5]:
        phrase = _feature_to_behavior_phrase(item["feature"])
        if phrase not in phrases:
            phrases.append(phrase)
        if len(phrases) == 3:
            break

    if not phrases:
        phrases = ["flow characteristics"]

    if len(phrases) == 1:
        reason_str = phrases[0]
    elif len(phrases) == 2:
        reason_str = f"{phrases[0]} and {phrases[1]}"
    else:
        reason_str = f"{phrases[0]}, {phrases[1]} and {phrases[2]}"

    if not is_malicious:
        return (
            f"Normal traffic observed on {affected_service}; {reason_str} "
            f"align with the learned baseline behavior."
        )

    rate_note = ""
    if repeated_attempts > 1 or burst_rpm >= 60:
        rate_note = f" (observed {repeated_attempts} attempts, ~{int(round(burst_rpm))} req/min)"

    return (
        f"{risk_level.title()}-risk {prediction} intrusion detected on {affected_service}{rate_note} "
        f"because {reason_str} significantly differed from the learned normal behavior."
    )


def assess_threat_specs(
    prediction: str,
    is_malicious: bool,
    confidence: float,
    anomaly_score: Optional[float],
    dest_port: float,
    top_features: List[Dict[str, Any]],
    repeated_attempts: int = 1,
    requests_per_min: float = 1.0,
) -> Dict[str, Any]:
    """Compute all 7 threat specifications, response action, and XAI explanation."""
    threat_prob_pct = round(confidence * 100.0 if is_malicious else (1.0 - confidence) * 100.0, 2)
    severity_label, severity_weight = map_attack_severity(prediction, is_malicious)
    affected_service = map_affected_service(dest_port)
    anomaly_pct, anomaly_label = compute_behavioral_anomaly_pct(anomaly_score)

    # Scale repeated attempts & request rate to 0-100
    attempt_factor = min(100.0, (max(0, repeated_attempts - 1) / 15.0) * 100.0)
    rate_factor = min(100.0, (max(0.0, requests_per_min - 10.0) / 300.0) * 100.0)
    repeat_score = max(attempt_factor, rate_factor)

    if not is_malicious:
        overall_risk = round(min(28.0, anomaly_pct * 0.30 + threat_prob_pct * 0.25), 1)
    else:
        overall_risk = (
            0.35 * threat_prob_pct
            + 0.30 * severity_weight
            + 0.20 * max(anomaly_pct, 45.0)
            + 0.15 * repeat_score
        )
        # Escalate naturally when repeated critical attacks persist
        if severity_label == "CRITICAL" and repeated_attempts >= 12 and threat_prob_pct >= 88.0:
            overall_risk = max(overall_risk, 95.5)
        elif severity_label == "CRITICAL" and repeated_attempts >= 6 and threat_prob_pct >= 85.0:
            overall_risk = max(overall_risk, 91.0)
        elif repeated_attempts >= 3 and threat_prob_pct >= 80.0:
            overall_risk = max(overall_risk, 76.0)
        overall_risk = round(min(99.9, max(30.0, overall_risk)), 1)

    risk_level, response_action = determine_risk_tier(overall_risk)
    explanation = build_decision_explanation(
        prediction=prediction,
        is_malicious=is_malicious,
        risk_level=risk_level,
        affected_service=affected_service,
        top_features=top_features,
        repeated_attempts=repeated_attempts,
        burst_rpm=requests_per_min,
    )

    return {
        "threat_probability": threat_prob_pct,
        "attack_severity": severity_label,
        "affected_service": affected_service,
        "repeated_attempts": repeated_attempts,
        "requests_per_min": round(requests_per_min, 1),
        "behavioral_anomaly_pct": anomaly_pct,
        "behavioral_anomaly_label": anomaly_label,
        "overall_risk_score": overall_risk,
        "risk_level": risk_level,
        "recommended_response": response_action,
        "decision_explanation": explanation,
    }


class AutonomousMitigator:
    """
    Closed-loop mitigation & verification engine for live network traffic:
    Detect Attack -> Enforce Response -> Monitor Traffic Again -> Verify Stop or Escalate.
    """

    ACTION_ORDER = ["Monitor", "Alert", "Rate-limit/block", "Block source", "Isolate affected host"]

    def __init__(self, check_window_sec: float = 3.0):
        self._lock = threading.Lock()
        self.check_window_sec = check_window_sec
        self._incoming_ts: Dict[str, deque] = defaultdict(deque)
        self._allowed_ts: Dict[str, deque] = defaultdict(deque)
        self.active_mitigations: Dict[str, Dict[str, Any]] = {}
        self.isolated_ports: Dict[int, Dict[str, Any]] = {}
        self.verification_logs: List[Dict[str, Any]] = []

    def _prune_and_rpm(self, dq: deque, now: float, window: float = 10.0) -> float:
        while dq and (now - dq[0]) > window:
            dq.popleft()
        if not dq:
            return 0.0
        elapsed = max(1.0, min(window, now - dq[0] + 0.25))
        return round((len(dq) / elapsed) * 60.0, 1)

    def check_inbound(self, client_ip: str, dest_port: int) -> Tuple[bool, str]:
        """
        Called when a new TCP connection arrives.
        Returns (allow_connection, enforcement_note).
        """
        now = time.time()
        with self._lock:
            self._incoming_ts[client_ip].append(now)

            if dest_port in self.isolated_ports:
                iso = self.isolated_ports[dest_port]
                iso["dropped"] += 1
                return (False, f"HOST/PORT ISOLATED (Port {dest_port})")

            mit = self.active_mitigations.get(client_ip)
            if mit:
                action = mit["action"]
                if action in ("Block source", "Isolate affected host"):
                    mit["dropped"] += 1
                    return (False, f"{action.upper()} ({client_ip})")
                if action == "Rate-limit/block":
                    # Allow at most 1 connection every 1.0s during rate-limiting
                    if (now - mit.get("last_allowed", 0.0)) < 1.0:
                        mit["dropped"] += 1
                        return (False, f"RATE-LIMITED ({client_ip})")
                    mit["last_allowed"] = now

            self._allowed_ts[client_ip].append(now)
            return (True, "ALLOWED")

    def register_verdict(
        self,
        client_ip: str,
        dest_port: int,
        risk_specs: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """
        Enforce autonomous response based on risk score and verify post-response traffic.
        Returns a verification/escalation event dict when a state transition occurs.
        """
        now = time.time()
        action = risk_specs["recommended_response"]
        risk_score = risk_specs["overall_risk_score"]

        with self._lock:
            incoming_rpm = self._prune_and_rpm(self._incoming_ts[client_ip], now)
            allowed_rpm = self._prune_and_rpm(self._allowed_ts[client_ip], now)

            existing = self.active_mitigations.get(client_ip)

            # Check if an existing mitigation is due for post-response verification
            if existing and not existing["verified"] and (now - existing["applied_at"]) >= self.check_window_sec:
                before_rpm = existing["before_rpm"]
                # Measure traffic still getting through after mitigation
                after_rpm = allowed_rpm
                stopped = (after_rpm <= max(40.0, before_rpm * 0.25))

                if stopped:
                    existing["verified"] = True
                    existing["after_rpm"] = after_rpm
                    existing["status"] = "VERIFIED_MITIGATED"
                    event = {
                        "type": "VERIFICATION",
                        "client_ip": client_ip,
                        "action": existing["action"],
                        "before_rpm": before_rpm,
                        "after_rpm": after_rpm,
                        "dropped_packets": existing["dropped"],
                        "attack_stopped": True,
                        "result": "SUCCESS — Attack traffic mitigated",
                    }
                    self.verification_logs.append(event)
                    return event
                else:
                    # Escalate to next stricter response tier
                    cur_idx = self.ACTION_ORDER.index(existing["action"]) if existing["action"] in self.ACTION_ORDER else 2
                    next_idx = min(len(self.ACTION_ORDER) - 1, cur_idx + 1)
                    next_action = self.ACTION_ORDER[next_idx]
                    existing["action"] = next_action
                    existing["applied_at"] = now
                    if next_action == "Isolate affected host":
                        self.isolated_ports[dest_port] = {"since": now, "dropped": 0, "reason": f"Escalated from {client_ip}"}
                    event = {
                        "type": "ESCALATION",
                        "client_ip": client_ip,
                        "action": next_action,
                        "before_rpm": before_rpm,
                        "after_rpm": after_rpm,
                        "dropped_packets": existing["dropped"],
                        "attack_stopped": False,
                        "result": f"ESCALATED — Traffic persisted ({after_rpm}/min), upgraded to {next_action}",
                    }
                    self.verification_logs.append(event)
                    return event

            # Apply new mitigation if risk >= 75 and not yet mitigated (or needs stricter tier)
            if risk_score >= 75.0:
                if not existing:
                    self.active_mitigations[client_ip] = {
                        "action": action,
                        "applied_at": now,
                        "before_rpm": max(incoming_rpm, risk_specs.get("requests_per_min", 1.0)),
                        "after_rpm": None,
                        "dropped": 0,
                        "verified": False,
                        "status": "ENFORCING",
                        "last_allowed": now,
                    }
                    if action == "Isolate affected host":
                        self.isolated_ports[dest_port] = {"since": now, "dropped": 0, "reason": f"Severe risk {risk_score}% from {client_ip}"}
                    return {
                        "type": "ENFORCEMENT",
                        "client_ip": client_ip,
                        "action": action,
                        "before_rpm": self.active_mitigations[client_ip]["before_rpm"],
                        "risk_score": risk_score,
                        "result": f"ENFORCED — {action} on {client_ip} (monitoring post-response rate...)",
                    }
        return None

    def sweep_verifications(self) -> List[Dict[str, Any]]:
        """Verify all active mitigations whose check window has elapsed (even if all new packets were blocked)."""
        now = time.time()
        events: List[Dict[str, Any]] = []
        with self._lock:
            for ip, mit in list(self.active_mitigations.items()):
                if not mit["verified"] and (now - mit["applied_at"]) >= self.check_window_sec:
                    after_rpm = self._prune_and_rpm(self._allowed_ts[ip], now)
                    before_rpm = mit["before_rpm"]
                    stopped = (after_rpm <= max(40.0, before_rpm * 0.25))
                    mit["verified"] = True
                    mit["after_rpm"] = after_rpm
                    mit["status"] = "VERIFIED_MITIGATED" if stopped else "ESCALATED"
                    ev = {
                        "type": "VERIFICATION" if stopped else "ESCALATION",
                        "client_ip": ip,
                        "action": mit["action"],
                        "before_rpm": before_rpm,
                        "after_rpm": after_rpm,
                        "dropped_packets": mit["dropped"],
                        "attack_stopped": stopped,
                        "result": (
                            f"SUCCESS — Attack stopped (Before: {before_rpm} req/min -> After: {after_rpm} req/min, Dropped: {mit['dropped']})"
                            if stopped
                            else f"ESCALATE — Attack continued ({after_rpm} req/min)"
                        ),
                    }
                    self.verification_logs.append(ev)
                    events.append(ev)
        return events
