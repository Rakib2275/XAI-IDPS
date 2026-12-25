"""Traffic capture: replay CSV, live Scapy sniffer, and Nginx/Apache weblog tailer."""

import os
import re
import sys
import time
import random
import argparse
from collections import defaultdict, deque
import numpy as np
import pandas as pd

LIVE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if LIVE_DIR not in sys.path:
    sys.path.insert(0, LIVE_DIR)

from config import DEMO_SAMPLES_PATH
from pipeline import XAIIDPSPipeline

COMBINED_LOG_RE = re.compile(
    r'^(?P<ip>\S+)\s+\S+\s+\S+\s+\[[^\]]+\]\s+"(?P<method>\S+)\s+(?P<path>\S+)\s+[^"]*"\s+(?P<status>\d+)\s+\S+\s+"[^"]*"\s+"(?P<ua>[^"]*)"'
)

SIM_IPS = [
    "185.220.101.1",
    "45.33.32.156",
    "103.4.145.10",
    "198.51.100.42",
    "91.189.88.142",
    "203.0.113.25",
]
SIM_UAS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0.0.0",
    "sqlmap/1.7.11#stable",
    "THC-Hydra/9.5",
    "python-requests/2.32.3",
    "curl/8.6.0",
]


def run_replay(limit: int = 20, interval_s: float = 0.8):
    if not os.path.exists(DEMO_SAMPLES_PATH):
        raise FileNotFoundError(f"Demo CSV missing: {DEMO_SAMPLES_PATH}")

    df = pd.read_csv(DEMO_SAMPLES_PATH)
    if "True_Label" in df.columns:
        attacks = df[
            ~df["True_Label"].astype(str).str.lower().isin(["normal", "benign"])
        ]
        normals = df[df["True_Label"].astype(str).str.lower().isin(["normal", "benign"])]
        n_atk = min(max(1, limit - 4), len(attacks))
        n_norm = min(4, len(normals))
        chosen = pd.concat(
            [
                attacks.sample(n=n_atk, random_state=42),
                normals.sample(n=n_norm, random_state=42),
            ]
        ).sample(frac=1, random_state=42)
    else:
        chosen = df.sample(n=min(limit, len(df)), random_state=42)

    pipe = XAIIDPSPipeline(demo_simulate_geo=True, load_ai=True)
    print(f"[Replay] Streaming {len(chosen)} flows...")
    try:
        for i, (_, row) in enumerate(chosen.iterrows(), start=1):
            feats = row.drop(labels=["True_Label"], errors="ignore").to_dict()
            src_ip = random.choice(SIM_IPS)
            ua = random.choice(SIM_UAS)
            res = pipe.process_flow(src_ip, feats, user_agent=ua, log_benign=False)
            print(
                f"[{i}/{len(chosen)}] {src_ip} -> {res['attack_type']} "
                f"({res['confidence']*100:.1f}%) | {res['action_taken']} | "
                f"detect={res['detect_latency_ms']}ms"
            )
            time.sleep(interval_s)
    finally:
        pipe.close()


class FlowAggregator:
    """5-tuple flow builder extracting common CICIDS-2017 live Top-15 features."""

    def __init__(self, timeout_s: float = 3.0):
        self.timeout_s = timeout_s
        self.flows = {}

    def ingest_packet(self, pkt):
        from scapy.all import IP, TCP, UDP

        if not pkt.haslayer(IP):
            return
        ip_layer = pkt[IP]
        src_ip, dst_ip = ip_layer.src, ip_layer.dst
        proto = int(ip_layer.proto)
        ttl = int(ip_layer.ttl)
        pkt_len = len(pkt)
        src_port, dst_port, win = 0, 0, 0

        if pkt.haslayer(TCP):
            src_port = int(pkt[TCP].sport)
            dst_port = int(pkt[TCP].dport)
            win = int(pkt[TCP].window)
        elif pkt.haslayer(UDP):
            src_port = int(pkt[UDP].sport)
            dst_port = int(pkt[UDP].dport)

        now = time.time()
        fwd_key = (src_ip, dst_ip, src_port, dst_port, proto)
        rev_key = (dst_ip, src_ip, dst_port, src_port, proto)

        if fwd_key in self.flows:
            f = self.flows[fwd_key]
            f["last"] = now
            f["all_lens"].append(pkt_len)
            f["fwd_lens"].append(pkt_len)
        elif rev_key in self.flows:
            f = self.flows[rev_key]
            f["last"] = now
            f["all_lens"].append(pkt_len)
            f["bwd_lens"].append(pkt_len)
            if f["init_win_bwd"] == 0 and win > 0:
                f["init_win_bwd"] = win
        else:
            self.flows[fwd_key] = {
                "src_ip": src_ip,
                "src_port": src_port,
                "dst_port": dst_port,
                "start": now,
                "last": now,
                "ttl": ttl,
                "init_win_fwd": win,
                "init_win_bwd": 0,
                "all_lens": [pkt_len],
                "fwd_lens": [pkt_len],
                "bwd_lens": [],
            }

    def pop_expired(self) -> list:
        now = time.time()
        expired = [k for k, f in self.flows.items() if now - f["last"] >= self.timeout_s]
        ready = []
        for k in expired:
            f = self.flows.pop(k)
            all_l = np.array(f["all_lens"], dtype=np.float32)
            fwd_l = np.array(f["fwd_lens"], dtype=np.float32)
            bwd_l = (
                np.array(f["bwd_lens"], dtype=np.float32)
                if f["bwd_lens"]
                else np.array([0.0], dtype=np.float32)
            )
            duration_us = max(1.0, (f["last"] - f["start"]) * 1_000_000.0)

            feats = {
                "Dst Port": f["dst_port"],
                "Destination Port": f["dst_port"],
                "Src Port": f["src_port"],
                "Flow Duration": duration_us,
                "Total TCP Flow Time": duration_us,
                "FWD Init Win Bytes": f["init_win_fwd"],
                "Init_Win_bytes_forward": f["init_win_fwd"],
                "Bwd Init Win Bytes": f["init_win_bwd"],
                "Init_Win_bytes_backward": f["init_win_bwd"],
                "Packet Length Std": float(all_l.std()),
                "Packet Length Mean": float(all_l.mean()),
                "Packet Length Variance": float(all_l.var()),
                "Max Packet Length": float(all_l.max()),
                "Min Packet Length": float(all_l.min()),
                "Average Packet Size": float(all_l.mean()),
                "Total Length of Fwd Packet": float(fwd_l.sum()),
                "Total Length of Fwd Packets": float(fwd_l.sum()),
                "Total Length of Bwd Packets": float(bwd_l.sum()),
                "Subflow Fwd Bytes": float(fwd_l.sum()),
                "Subflow Bwd Bytes": float(bwd_l.sum()),
                "Bwd Packet Length Std": float(bwd_l.std()),
                "Bwd Packet Length Mean": float(bwd_l.mean()),
                "Bwd Packet Length Max": float(bwd_l.max()),
                "Total Bwd packets": len(f["bwd_lens"]),
                "Total Fwd Packets": len(f["fwd_lens"]),
                "Total Backward Packets": len(f["bwd_lens"]),
            }
            ready.append((f["src_ip"], feats, f["ttl"], f["init_win_fwd"]))
        return ready


def run_live(iface: str = None, timeout_s: float = 3.0):
    from scapy.all import sniff

    pipe = XAIIDPSPipeline(demo_simulate_geo=True, load_ai=True)
    agg = FlowAggregator(timeout_s=timeout_s)
    print(f"[Live] Sniffing on iface={iface or 'default'} (Ctrl+C to stop)...")
    try:
        while True:
            sniff(iface=iface, prn=agg.ingest_packet, store=False, timeout=timeout_s)
            for src_ip, feats, ttl, win in agg.pop_expired():
                res = pipe.process_flow(
                    src_ip, feats, ttl=ttl, tcp_window=win, log_benign=False
                )
                if res["is_attack"]:
                    print(
                        f"[ALERT] {src_ip} -> {res['attack_type']} ({res['confidence']*100:.1f}%) | {res['action_taken']}"
                    )
    except KeyboardInterrupt:
        print("\n[Live] Stopped.")
    finally:
        pipe.close()


def run_weblog(log_file: str, from_start: bool = False):
    if not log_file or not os.path.exists(log_file):
        raise FileNotFoundError(f"Log file not found: {log_file}")

    pipe = XAIIDPSPipeline(demo_simulate_geo=True, load_ai=False)
    auth_fails = defaultdict(deque)
    print(f"[WebLog] Watching {log_file} (Ctrl+C to stop)...")

    try:
        with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
            if not from_start:
                f.seek(0, os.SEEK_END)
            while True:
                line = f.readline()
                if not line:
                    time.sleep(0.5)
                    continue
                m = COMBINED_LOG_RE.match(line.strip())
                if not m:
                    continue
                ip = m.group("ip")
                path = m.group("path")
                status = int(m.group("status"))
                ua = m.group("ua")

                attack_override = None
                conf_override = None
                extra = None

                if status in (401, 403) and "login" in path.lower():
                    now = time.time()
                    q = auth_fails[ip]
                    q.append(now)
                    while q and now - q[0] > 15:
                        q.popleft()
                    if len(q) >= 5:
                        attack_override = "Brute Force"
                        conf_override = 0.96
                        extra = f"{len(q)} failed auth log entries in 15s"

                res = pipe.process_http_event(
                    source_ip=ip,
                    path=path,
                    payload_text=path,
                    user_agent=ua,
                    attack_override=attack_override,
                    confidence_override=conf_override,
                    extra_reason=extra,
                )
                if res["is_attack"]:
                    print(
                        f"[LOG ALERT] {ip} -> {res['attack_type']} | {path} | {res['action_taken']}"
                    )
    except KeyboardInterrupt:
        print("\n[WebLog] Stopped.")
    finally:
        pipe.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["replay", "live", "weblog"], default="replay")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--interval", type=float, default=0.8)
    parser.add_argument("--iface", type=str, default=None)
    parser.add_argument("--log-file", type=str, default=None)
    parser.add_argument("--from-start", action="store_true")
    args = parser.parse_args()

    if args.mode == "replay":
        run_replay(limit=args.limit, interval_s=args.interval)
    elif args.mode == "live":
        run_live(iface=args.iface)
    else:
        run_weblog(log_file=args.log_file, from_start=args.from_start)
