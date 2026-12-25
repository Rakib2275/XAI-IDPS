"""Main XAI-IDPS pipeline: Detection -> Profiling -> SHAP XAI -> Prevention -> SQLite."""

import os
import sys
import time

LIVE_DIR = os.path.dirname(os.path.abspath(__file__))
if LIVE_DIR not in sys.path:
    sys.path.insert(0, LIVE_DIR)

from database import init_db, log_alert
from module1_detection.ai_engine import AIEngine
from module1_detection.malware_scanner import MalwareScanner
from module2_profiling.geoip_profiler import GeoIPProfiler
from module2_profiling.device_fingerprint import fingerprint_user_agent, fingerprint_packet
from module3_xai_engine.explainer import XAIExplainer
from module3_xai_engine.narrative_generator import generate_narrative
from module4_prevention.blocker import PreventionEngine, SlidingWindowRateLimiter


class XAIIDPSPipeline:
    def __init__(self, demo_simulate_geo: bool = True, load_ai: bool = True):
        init_db()
        self.demo_simulate_geo = demo_simulate_geo
        self.ai_engine = AIEngine() if load_ai else None
        self.explainer = (
            XAIExplainer(
                self.ai_engine.model,
                self.ai_engine.feature_names,
                self.ai_engine.class_names,
            )
            if self.ai_engine
            else None
        )
        self.malware_scanner = MalwareScanner()
        self.geo_profiler = GeoIPProfiler()
        self.blocker = PreventionEngine()
        self.rate_limiter = SlidingWindowRateLimiter()

    def process_flow(
        self,
        source_ip: str,
        features: dict,
        user_agent: str = "",
        ttl: int = None,
        tcp_window: int = None,
        log_benign: bool = False,
    ) -> dict:
        if not self.ai_engine:
            raise RuntimeError("AI Engine is not loaded (initialize with load_ai=True).")

        t0 = time.perf_counter()
        pred = self.ai_engine.predict(features)
        detect_ms = (time.perf_counter() - t0) * 1000.0

        if not pred["is_attack"] and not log_benign:
            return {
                "is_attack": False,
                "attack_type": pred["attack_type"],
                "confidence": pred["confidence"],
                "action_taken": "ALLOWED",
                "detect_latency_ms": round(detect_ms, 3),
                "mitigation_latency_ms": 0.0,
            }

        geo = self.geo_profiler.profile_ip(source_ip, demo_simulate=self.demo_simulate_geo)
        dev = (
            fingerprint_user_agent(user_agent)
            if user_agent
            else fingerprint_packet(ttl=ttl, tcp_window=tcp_window, src_ip=source_ip)
        )

        shap_res = {"all_values": {}, "top_features": [], "latency_ms": 0.0}
        if pred["is_attack"] and self.explainer:
            shap_res = self.explainer.explain_shap(
                pred["feature_df"], class_idx=pred["class_idx"], top_k=5
            )

        mitigation = self.blocker.decide_and_mitigate(
            source_ip=source_ip,
            attack_type=pred["attack_type"],
            confidence=pred["confidence"],
            is_attack=pred["is_attack"],
        )

        narrative = generate_narrative(
            attack_type=pred["attack_type"],
            confidence=pred["confidence"],
            shap_top=shap_res["top_features"],
            geo_profile=geo,
            device_info=dev,
            action_taken=mitigation["action_taken"],
        )

        alert = {
            "source_ip": source_ip,
            "attack_type": pred["attack_type"],
            "confidence": pred["confidence"],
            "tier": mitigation["tier"],
            "action_taken": mitigation["action_taken"],
            "country": geo["country"],
            "city": geo["city"],
            "latitude": geo["latitude"],
            "longitude": geo["longitude"],
            "isp": geo["isp"],
            "device_os": dev.get("device_os", "Unknown"),
            "browser_tool": dev.get("browser_tool", "Raw Flow"),
            "abuse_score": geo["abuse_score"],
            "malware_family": None,
            "xai_narrative": narrative,
            "shap_values": shap_res["all_values"],
            "features": {
                k: round(float(v), 4) for k, v in pred["feature_df"].iloc[0].items()
            },
            "detect_latency_ms": round(detect_ms, 3),
            "mitigation_latency_ms": mitigation["mitigation_latency_ms"],
            "status": mitigation["status"],
        }
        alert["id"] = log_alert(alert)
        alert["is_attack"] = pred["is_attack"]
        return alert

    def process_http_event(
        self,
        source_ip: str,
        path: str = "/",
        payload_text: str = "",
        user_agent: str = "",
        file_bytes: bytes = None,
        filename: str = None,
        attack_override: str = None,
        confidence_override: float = None,
        extra_reason: str = None,
        check_vt: bool = False,
    ) -> dict:
        t0 = time.perf_counter()
        malware_info = {
            "is_malicious": False,
            "malware_family": None,
            "engines_triggered": [],
        }

        if file_bytes is not None:
            malware_info = self.malware_scanner.scan_bytes(file_bytes, check_vt=check_vt)
        elif payload_text:
            malware_info = self.malware_scanner.scan_text(payload_text)

        is_attack = bool(malware_info["is_malicious"] or attack_override)
        detect_ms = (time.perf_counter() - t0) * 1000.0

        if not is_attack:
            return {
                "is_attack": False,
                "action_taken": "ALLOWED",
                "malware_info": malware_info,
                "detect_latency_ms": round(detect_ms, 3),
                "mitigation_latency_ms": 0.0,
            }

        if malware_info["is_malicious"]:
            attack_type = attack_override or (
                "Malware Upload" if file_bytes is not None else "Web Attack"
            )
            confidence = (
                confidence_override if confidence_override is not None else 0.99
            )
        else:
            attack_type = attack_override
            confidence = (
                confidence_override if confidence_override is not None else 0.96
            )

        geo = self.geo_profiler.profile_ip(source_ip, demo_simulate=self.demo_simulate_geo)
        dev = fingerprint_user_agent(user_agent)

        mitigation = self.blocker.decide_and_mitigate(
            source_ip=source_ip,
            attack_type=attack_type,
            confidence=confidence,
            is_attack=True,
            malware_info=malware_info if malware_info["is_malicious"] else None,
            file_bytes=file_bytes if malware_info["is_malicious"] else None,
            filename=filename,
        )

        reason = extra_reason or (
            f"HTTP path={path}" + (f", file={filename}" if filename else "")
        )
        narrative = generate_narrative(
            attack_type=attack_type,
            confidence=confidence,
            geo_profile=geo,
            device_info=dev,
            malware_info=malware_info,
            action_taken=mitigation["action_taken"],
            extra_reason=reason,
        )

        alert = {
            "source_ip": source_ip,
            "attack_type": attack_type,
            "confidence": confidence,
            "tier": mitigation["tier"],
            "action_taken": mitigation["action_taken"],
            "country": geo["country"],
            "city": geo["city"],
            "latitude": geo["latitude"],
            "longitude": geo["longitude"],
            "isp": geo["isp"],
            "device_os": dev.get("device_os", "Unknown"),
            "browser_tool": dev.get("browser_tool", "Unknown"),
            "abuse_score": geo["abuse_score"],
            "malware_family": malware_info.get("malware_family"),
            "xai_narrative": narrative,
            "shap_values": {},
            "features": {"http_path": path},
            "detect_latency_ms": round(detect_ms, 3),
            "mitigation_latency_ms": mitigation["mitigation_latency_ms"],
            "status": mitigation["status"],
        }
        alert["id"] = log_alert(alert)
        alert["is_attack"] = True
        alert["malware_info"] = malware_info
        alert["quarantined_path"] = mitigation["quarantined_path"]
        return alert

    def close(self):
        self.geo_profiler.close()
