"""SQLite WAL-mode persistence for XAI-IDPS alerts and active IP blocklist."""

import os
import sys
import json
import sqlite3
from contextlib import closing
from datetime import datetime

LIVE_DIR = os.path.dirname(os.path.abspath(__file__))
if LIVE_DIR not in sys.path:
    sys.path.insert(0, LIVE_DIR)

from config import DB_PATH


def get_connection():
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=10000;")
    return conn


def init_db():
    with closing(get_connection()) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    source_ip TEXT NOT NULL,
                    attack_type TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    tier TEXT NOT NULL,
                    action_taken TEXT NOT NULL,
                    country TEXT DEFAULT 'Unknown',
                    city TEXT DEFAULT 'Unknown',
                    latitude REAL DEFAULT 0.0,
                    longitude REAL DEFAULT 0.0,
                    isp TEXT DEFAULT 'Unknown',
                    device_os TEXT DEFAULT 'Unknown',
                    browser_tool TEXT DEFAULT 'Unknown',
                    abuse_score INTEGER DEFAULT 0,
                    malware_family TEXT DEFAULT NULL,
                    xai_narrative TEXT DEFAULT '',
                    shap_json TEXT DEFAULT '{}',
                    features_json TEXT DEFAULT '{}',
                    detect_latency_ms REAL DEFAULT 0.0,
                    mitigation_latency_ms REAL DEFAULT 0.0,
                    status TEXT DEFAULT 'OPEN'
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS blocked_ips (
                    ip TEXT PRIMARY KEY,
                    reason TEXT NOT NULL,
                    blocked_by TEXT NOT NULL,
                    blocked_at TEXT NOT NULL,
                    active INTEGER DEFAULT 1
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alerts(id DESC)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_alerts_ip ON alerts(source_ip)")


def log_alert(alert: dict) -> int:
    ts = alert.get("timestamp") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with closing(get_connection()) as conn:
        with conn:
            cur = conn.execute(
                """
                INSERT INTO alerts (
                    timestamp, source_ip, attack_type, confidence, tier, action_taken,
                    country, city, latitude, longitude, isp,
                    device_os, browser_tool, abuse_score, malware_family,
                    xai_narrative, shap_json, features_json,
                    detect_latency_ms, mitigation_latency_ms, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    alert["source_ip"],
                    alert["attack_type"],
                    float(alert["confidence"]),
                    alert["tier"],
                    alert["action_taken"],
                    alert.get("country", "Unknown"),
                    alert.get("city", "Unknown"),
                    float(alert.get("latitude", 0.0)),
                    float(alert.get("longitude", 0.0)),
                    alert.get("isp", "Unknown"),
                    alert.get("device_os", "Unknown"),
                    alert.get("browser_tool", "Unknown"),
                    int(alert.get("abuse_score", 0)),
                    alert.get("malware_family"),
                    alert.get("xai_narrative", ""),
                    json.dumps(alert.get("shap_values", {})),
                    json.dumps(alert.get("features", {})),
                    float(alert.get("detect_latency_ms", 0.0)),
                    float(alert.get("mitigation_latency_ms", 0.0)),
                    alert.get("status", "OPEN"),
                ),
            )
            return cur.lastrowid


def block_ip(ip: str, reason: str, blocked_by: str = "AUTO"):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with closing(get_connection()) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO blocked_ips (ip, reason, blocked_by, blocked_at, active)
                VALUES (?, ?, ?, ?, 1)
                ON CONFLICT(ip) DO UPDATE SET
                    reason=excluded.reason,
                    blocked_by=excluded.blocked_by,
                    blocked_at=excluded.blocked_at,
                    active=1
                """,
                (ip, reason, blocked_by, now),
            )


def unblock_ip(ip: str):
    with closing(get_connection()) as conn:
        with conn:
            conn.execute("UPDATE blocked_ips SET active = 0 WHERE ip = ?", (ip,))


def is_ip_blocked(ip: str) -> bool:
    with closing(get_connection()) as conn:
        row = conn.execute(
            "SELECT active FROM blocked_ips WHERE ip = ?", (ip,)
        ).fetchone()
        return bool(row and row["active"] == 1)


def get_blocked_ips(active_only: bool = True) -> list:
    query = "SELECT * FROM blocked_ips"
    if active_only:
        query += " WHERE active = 1"
    query += " ORDER BY blocked_at DESC"
    with closing(get_connection()) as conn:
        return [dict(r) for r in conn.execute(query).fetchall()]


def get_recent_alerts(limit: int = 100) -> list:
    with closing(get_connection()) as conn:
        rows = conn.execute(
            "SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (int(limit),)
        ).fetchall()
        return [dict(r) for r in rows]


def update_alert_action(alert_id: int, action_taken: str, status: str = "RESOLVED"):
    with closing(get_connection()) as conn:
        with conn:
            conn.execute(
                "UPDATE alerts SET action_taken = ?, status = ? WHERE id = ?",
                (action_taken, status, int(alert_id)),
            )


if __name__ == "__main__":
    init_db()
    test_ip = "203.0.113.99"
    aid = log_alert(
        {
            "source_ip": test_ip,
            "attack_type": "DoS",
            "confidence": 0.984,
            "tier": "TIER 1",
            "action_taken": "AUTO_BLOCKED",
            "country": "TestLand",
            "xai_narrative": "Self-test alert",
        }
    )
    block_ip(test_ip, "Self-test DoS", "AUTO")
    print(f"DB OK at {DB_PATH} | Alert ID={aid} | Blocked={is_ip_blocked(test_ip)}")
    with closing(get_connection()) as conn:
        with conn:
            conn.execute("DELETE FROM alerts WHERE id = ?", (aid,))
            conn.execute("DELETE FROM blocked_ips WHERE ip = ?", (test_ip,))
    print("Self-test cleaned up.")
