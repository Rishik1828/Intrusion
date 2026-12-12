"""
Shared Test Runner for Per-Class Intrusion Detection Pattern Tests.
Avoids duplicating inference, risk scoring, SHAP reporting, and assertion logic
across all 15 attack/benign test files.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Any, List

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from training.predict import IntrusionPredictor

CLASS_TO_LIVE_MODE = {
    "BENIGN": "benign",
    "Bot": "bot",
    "DDoS": "ddos",
    "DoS GoldenEye": "dos-goldeneye",
    "DoS Hulk": "dos-hulk",
    "DoS Slowhttptest": "dos-slowhttptest",
    "DoS slowloris": "dos-slowloris",
    "FTP-Patator": "ftp-patator",
    "Heartbleed": "heartbleed",
    "Infiltration": "infiltration",
    "PortScan": "portscan",
    "SSH-Patator": "ssh-patator",
    "Web Attack - Brute Force": "web-bruteforce",
    "Web Attack - Sql Injection": "sqli",
    "Web Attack - XSS": "xss",
}

_PREDICTOR = None


def get_predictor() -> IntrusionPredictor:
    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = IntrusionPredictor()
    return _PREDICTOR


def run_class_tests(
    target_class: str,
    overview: str,
    patterns: List[Dict[str, Any]],
) -> bool:
    """Run offline pattern tests OR live network attack if --target <IP> is provided."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--target", default=None, help="Target IP running live_sensor.py")
    parser.add_argument("--rate", type=int, default=50, help="Packet rate for DDoS")
    args, _ = parser.parse_known_args()

    if args.target:
        from tools.attacker_sim import MODE_DISPATCH
        mode = CLASS_TO_LIVE_MODE.get(target_class)
        if not mode or mode not in MODE_DISPATCH:
            print(f"[!] No live attack mode mapped for {target_class}")
            return False
        print(f"\n[LIVE ATTACK] Sending '{target_class}' ({mode}) to {args.target} ...")
        MODE_DISPATCH[mode](args.target, args.rate)
        return True

    predictor = get_predictor()
    print("\n" + "=" * 88)
    print(f"TEST SUITE: {target_class} ({len(patterns)} Patterns)")
    print("=" * 88)
    print(f"What it is: {overview}\n")

    passed = 0
    for idx, pat in enumerate(patterns, 1):
        res = predictor.predict_flow(
            pat["features"],
            repeated_attempts=pat.get("repeated_attempts", 1),
            requests_per_min=pat.get("requests_per_min", 1.0),
        )
        ok = (res["prediction"] == target_class)
        if ok:
            passed += 1
        status = "PASS" if ok else f"FAIL (got {res['prediction']})"

        top_shap = ", ".join(
            f"{f['feature']} (SHAP={f.get('shap_value')})"
            for f in res["top_contributing_features"][:3]
        )
        print(f"[{idx}/{len(patterns)}] {pat['name']} -> [{status}]")
        print(f"  Pattern Info       : {pat['description']}")
        print(f"  Threat Probability : {res['threat_probability']}% | Severity: {res['attack_severity']} | Service: {res['affected_service']}")
        print(f"  Behavioral Anomaly : {res['behavioral_anomaly_pct']}% ({res['behavioral_anomaly_label']}) | Repeated: {res['repeated_attempts']} ({res['requests_per_min']}/min)")
        print(f"  Overall Risk       : {res['overall_risk_score']}% ({res['risk_level']}) -> Action: {res['recommended_response']}")
        print(f"  AI Explanation     : {res['decision_explanation']}")
        print(f"  Top SHAP Features  : {top_shap}\n")

    print("-" * 88)
    print(f"SUMMARY [{target_class}]: {passed}/{len(patterns)} patterns classified correctly.")
    print("=" * 88)
    return passed == len(patterns)
