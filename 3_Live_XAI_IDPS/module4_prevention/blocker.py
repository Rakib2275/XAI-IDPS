"""Tiered prevention (TIER 1/2/3), sliding-window rate limiter, and OS firewall."""

import os
import sys
import time
import platform
import ipaddress
import subprocess
from collections import defaultdict, deque

LIVE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if LIVE_DIR not in sys.path:
    sys.path.insert(0, LIVE_DIR)

from config import (
    AUTO_BLOCK_THRESHOLD,
    HITL_THRESHOLD,
    BLOCK_MODE,
    RATE_LIMIT_MAX_REQ,
    RATE_LIMIT_WINDOW_S,
)
from database import block_ip, unblock_ip
from module4_prevention.quarantine import quarantine_file, quarantine_bytes


def _is_valid_ip(ip: str) -> bool:
    try:
        ipaddress.ip_address(ip)
        return True
    except ValueError:
        return False


class SlidingWindowRateLimiter:
    def __init__(
        self,
        max_requests: int = RATE_LIMIT_MAX_REQ,
        window_seconds: int = RATE_LIMIT_WINDOW_S,
    ):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits = defaultdict(deque)

    def check(self, ip: str) -> tuple:
        now = time.time()
        q = self._hits[ip]
        q.append(now)
        while q and now - q[0] > self.window_seconds:
            q.popleft()
        allowed = len(q) <= self.max_requests
        return allowed, len(q)


class PreventionEngine:
    def __init__(self, mode: str = BLOCK_MODE):
        self.mode = mode.upper()

    def _apply_os_firewall(self, ip: str, unblock: bool = False) -> bool:
        if self.mode not in ("IPTABLES", "UFW") or platform.system() != "Linux":
            return False
        if not _is_valid_ip(ip):
            return False
        addr = ipaddress.ip_address(ip)
        if addr.is_loopback:
            return False

        try:
            if self.mode == "IPTABLES":
                flag = "-D" if unblock else "-A"
                cmd = ["iptables", flag, "INPUT", "-s", str(addr), "-j", "DROP"]
            else:
                cmd = (
                    ["ufw", "delete", "deny", "from", str(addr)]
                    if unblock
                    else ["ufw", "deny", "from", str(addr)]
                )
            subprocess.run(cmd, check=False, capture_output=True, timeout=3)
            return True
        except Exception:
            return False

    def decide_and_mitigate(
        self,
        source_ip: str,
        attack_type: str,
        confidence: float,
        is_attack: bool = True,
        malware_info: dict = None,
        file_path: str = None,
        file_bytes: bytes = None,
        filename: str = None,
    ) -> dict:
        t0 = time.perf_counter()
        confirmed_malware = bool(malware_info and malware_info.get("is_malicious"))
        quarantined_path = ""

        if confirmed_malware:
            tier = "TIER 1"
            reason = f"Confirmed Malware: {malware_info.get('malware_family') or 'Malicious Payload'}"
            block_ip(source_ip, reason, blocked_by="AUTO_MALWARE")
            self._apply_os_firewall(source_ip, unblock=False)

            sha = malware_info.get("sha256", "")
            if file_path and os.path.exists(file_path):
                quarantined_path = quarantine_file(file_path, sha)
            elif file_bytes is not None:
                quarantined_path = quarantine_bytes(
                    file_bytes, filename or "upload.bin", sha
                )

            action_taken = (
                "AUTO_BLOCKED_AND_QUARANTINED" if quarantined_path else "AUTO_BLOCKED"
            )
            status = "BLOCKED"

        elif is_attack and confidence >= AUTO_BLOCK_THRESHOLD:
            tier = "TIER 1"
            reason = f"Auto-block {attack_type} ({confidence * 100:.1f}%)"
            block_ip(source_ip, reason, blocked_by="AUTO_AI")
            self._apply_os_firewall(source_ip, unblock=False)
            action_taken = "AUTO_BLOCKED"
            status = "BLOCKED"

        elif is_attack and confidence >= HITL_THRESHOLD:
            tier = "TIER 2"
            action_taken = "PENDING_HITL"
            status = "OPEN"

        elif is_attack:
            tier = "TIER 3"
            action_taken = "MONITOR_ONLY"
            status = "MONITORING"

        else:
            tier = "BENIGN"
            action_taken = "ALLOWED"
            status = "RESOLVED"

        return {
            "tier": tier,
            "action_taken": action_taken,
            "status": status,
            "quarantined_path": quarantined_path,
            "mitigation_latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def manual_block(
        self, ip: str, reason: str = "Manual SOC Block", blocked_by: str = "ANALYST"
    ):
        block_ip(ip, reason, blocked_by=blocked_by)
        self._apply_os_firewall(ip, unblock=False)

    def unblock(self, ip: str):
        unblock_ip(ip)
        self._apply_os_firewall(ip, unblock=True)
