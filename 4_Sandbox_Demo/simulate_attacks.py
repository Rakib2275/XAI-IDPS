"""Full Sandbox Attack Simulator: Benign, SQLi, XSS, Brute Force, DoS, EICAR, Webshell, Tier 2/3, AI Flows."""

import os
import io
import sys
import time
import socket
import requests
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LIVE_DIR = os.path.join(ROOT_DIR, "3_Live_XAI_IDPS")
if LIVE_DIR not in sys.path:
    sys.path.insert(0, LIVE_DIR)

from config import DEMO_SAMPLES_PATH, RATE_LIMIT_MAX_REQ
from pipeline import XAIIDPSPipeline

BASE_URL = "http://127.0.0.1:5000"


def _safe_json(resp):
    try:
        return resp.json()
    except Exception:
        return resp.text[:120]


def test_benign():
    headers = {
        "X-Demo-Client-IP": "103.4.145.55",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0.0.0",
    }
    false_blocks = 0
    queries = ["thesis", "python tutorial", "explainable ai"]
    for q in queries:
        r = requests.get(f"{BASE_URL}/search", params={"q": q}, headers=headers, timeout=5)
        if r.status_code in (403, 429):
            false_blocks += 1
        print(f"[Benign] q='{q}' -> HTTP {r.status_code}")
    return len(queries), false_blocks


def test_sqli():
    headers = {"X-Demo-Client-IP": "185.220.101.1", "User-Agent": "sqlmap/1.7.11#stable"}
    t0 = time.perf_counter()
    r = requests.get(f"{BASE_URL}/search", params={"q": "' OR '1'='1 --"}, headers=headers, timeout=5)
    ms = (time.perf_counter() - t0) * 1000.0
    print(f"[SQLi] -> HTTP {r.status_code} ({ms:.1f} ms) | {_safe_json(r)}")
    r2 = requests.get(f"{BASE_URL}/search", params={"q": "hello"}, headers=headers, timeout=5)
    print(f"[SQLi Follow-up Block Check] -> HTTP {r2.status_code}")
    return r.status_code == 403 and r2.status_code == 403


def test_xss():
    headers = {"X-Demo-Client-IP": "91.189.88.142", "User-Agent": "Nikto/2.5.0"}
    r = requests.get(f"{BASE_URL}/search", params={"q": "<script>alert(1)</script>"}, headers=headers, timeout=5)
    print(f"[XSS] -> HTTP {r.status_code} | {_safe_json(r)}")
    return r.status_code == 403


def test_bruteforce():
    headers = {"X-Demo-Client-IP": "45.33.32.156", "User-Agent": "THC-Hydra/9.5"}
    for i in range(1, 7):
        r = requests.post(
            f"{BASE_URL}/login",
            json={"username": "admin", "password": f"guess{i}"},
            headers=headers,
            timeout=5,
        )
        print(f"[BruteForce #{i}] -> HTTP {r.status_code}")
        if r.status_code == 403:
            return True
    return False


def test_dos_burst():
    headers = {"X-Demo-Client-IP": "203.0.113.25", "User-Agent": "hping3/3.0"}
    burst = RATE_LIMIT_MAX_REQ + 4
    for i in range(1, burst + 1):
        r = requests.get(f"{BASE_URL}/search", params={"q": "ping"}, headers=headers, timeout=5)
        if r.status_code in (429, 403):
            print(f"[DoS Burst] Triggered HTTP {r.status_code} at req #{i} | {_safe_json(r)}")
            return True
    print("[DoS Burst] Limit did not trigger.")
    return False


def test_eicar_and_webshell():
    eicar = ("X5O!P%@AP[4\\PZX54(P^)7CC)7}$" + "EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*").encode("ascii")
    r1 = requests.post(
        f"{BASE_URL}/upload",
        files={"file": ("eicar_test.txt", io.BytesIO(eicar), "text/plain")},
        headers={"X-Demo-Client-IP": "198.51.100.42", "User-Agent": "curl/8.6.0"},
        timeout=5,
    )
    print(f"[EICAR Upload] -> HTTP {r1.status_code} | {_safe_json(r1)}")

    php_shell = ("<?" + "php " + "eval(" + "base64_decode(" + "$_POST['cmd'])); ?>").encode("ascii")
    r2 = requests.post(
        f"{BASE_URL}/upload",
        files={"file": ("shell_test.php", io.BytesIO(php_shell), "text/plain")},
        headers={"X-Demo-Client-IP": "198.51.100.88", "User-Agent": "python-requests/2.32.3"},
        timeout=5,
    )
    print(f"[PHP Webshell Upload] -> HTTP {r2.status_code} | {_safe_json(r2)}")
    return r1.status_code == 403 and r2.status_code == 403


def test_portscan_and_tiers(pipe: XAIIDPSPipeline):
    open_ports = []
    for port in (5000, 5001, 5002, 5003):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.2)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                open_ports.append(port)

    t2 = pipe.process_http_event(
        source_ip="45.33.32.210",
        path="/admin-probe",
        user_agent="Nmap Scripting Engine",
        attack_override="PortScan",
        confidence_override=0.84,
        extra_reason=f"Probed ports (open={open_ports})",
    )
    t3 = pipe.process_http_event(
        source_ip="103.4.145.77",
        path="/robots.txt",
        user_agent="Go-http-client/2.0",
        attack_override="Suspicious Recon",
        confidence_override=0.61,
        extra_reason="Low-confidence crawler pattern (monitor only)",
    )
    print(f"[Tier 2 HitL Seed] -> {t2['action_taken']} ({t2['confidence']*100:.0f}%)")
    print(f"[Tier 3 Monitor Seed] -> {t3['action_taken']} ({t3['confidence']*100:.0f}%)")


def test_ai_flow_replay(pipe: XAIIDPSPipeline, count: int = 8):
    if not os.path.exists(DEMO_SAMPLES_PATH):
        print(f"[AI Flow Replay] Skipped (missing {DEMO_SAMPLES_PATH})")
        return []

    df = pd.read_csv(DEMO_SAMPLES_PATH)
    if "True_Label" in df.columns:
        atk = df[~df["True_Label"].astype(str).str.lower().isin(["normal", "benign"])]
        sample_df = atk.head(count) if len(atk) >= count else df.head(count)
    else:
        sample_df = df.head(count)

    ips = ["185.220.101.9", "45.33.32.200", "91.189.88.199", "203.0.113.70"]
    lats = []
    for idx, (_, row) in enumerate(sample_df.iterrows()):
        feats = row.drop(labels=["True_Label"], errors="ignore").to_dict()
        res = pipe.process_flow(
            source_ip=ips[idx % len(ips)],
            features=feats,
            user_agent="python-requests/2.32.3",
            log_benign=False,
        )
        lats.append((res["detect_latency_ms"], res["mitigation_latency_ms"]))
        print(
            f"[AI Flow #{idx+1}] {res['attack_type']} ({res['confidence']*100:.1f}%) | "
            f"{res['action_taken']} | detect={res['detect_latency_ms']}ms | mitigate={res['mitigation_latency_ms']}ms"
        )
    return lats


if __name__ == "__main__":
    print("=== XAI-IDPS Layer 2 Full Sandbox Validation ===")
    total_b, fb = test_benign()
    sqli_ok = test_sqli()
    xss_ok = test_xss()
    bf_ok = test_bruteforce()
    dos_ok = test_dos_burst()
    mal_ok = test_eicar_and_webshell()

    pipe = XAIIDPSPipeline(demo_simulate_geo=True, load_ai=True)
    try:
        test_portscan_and_tiers(pipe)
        flow_lats = test_ai_flow_replay(pipe, count=8)
    finally:
        pipe.close()

    print("\n=== Validation Summary ===")
    print(f"Benign False-Block Rate : {fb}/{total_b} ({fb / total_b * 100:.1f}%)")
    print(f"SQLi Blocked            : {sqli_ok}")
    print(f"XSS Blocked             : {xss_ok}")
    print(f"Brute Force Blocked     : {bf_ok}")
    print(f"DoS Rate-Limit Blocked  : {dos_ok}")
    print(f"EICAR + Shell Blocked   : {mal_ok}")
    if flow_lats:
        print(f"Avg AI Detect Latency   : {sum(x[0] for x in flow_lats) / len(flow_lats):.2f} ms")
        print(f"Avg Mitigation Latency  : {sum(x[1] for x in flow_lats) / len(flow_lats):.2f} ms")
