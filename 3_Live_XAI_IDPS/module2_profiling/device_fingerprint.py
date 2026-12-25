"""Attacker device, OS, and HTTP tool fingerprinting (UA + p0f + TTL/Window)."""

import os
import socket
import struct
from user_agents import parse as parse_ua

ATTACK_TOOLS = {
    "sqlmap": "SQLMap Scanner",
    "nikto": "Nikto Web Scanner",
    "nmap": "Nmap Scripting Engine",
    "hydra": "THC-Hydra BruteForce",
    "gobuster": "Gobuster Enumerator",
    "dirb": "Dirb Scanner",
    "wpscan": "WPScan Tool",
    "burp": "Burp Suite",
    "metasploit": "Metasploit Framework",
    "hping": "hping3 Packet Crafter",
    "curl": "cURL CLI",
    "wget": "Wget CLI",
    "python-requests": "Python Requests Script",
    "httpx": "HTTPX Script",
    "go-http-client": "Go HTTP Client",
    "scapy": "Scapy Raw Packet Tool",
}


def fingerprint_user_agent(ua_string: str) -> dict:
    raw = (ua_string or "").strip()
    if not raw:
        return {
            "device_type": "Unknown",
            "device_os": "Unknown",
            "browser_tool": "Missing User-Agent",
            "is_attack_tool": False,
            "is_bot": False,
        }

    low = raw.lower()
    for sig, label in ATTACK_TOOLS.items():
        if sig in low:
            return {
                "device_type": "Automated Tool",
                "device_os": "Script / CLI",
                "browser_tool": label,
                "is_attack_tool": True,
                "is_bot": True,
            }

    ua = parse_ua(raw)
    if ua.is_mobile:
        dtype = "Mobile"
    elif ua.is_tablet:
        dtype = "Tablet"
    elif ua.is_pc:
        dtype = "Desktop"
    elif ua.is_bot:
        dtype = "Bot / Crawler"
    else:
        dtype = "Other"

    os_info = f"{ua.os.family} {ua.os.version_string}".strip() or "Unknown"
    browser_info = f"{ua.browser.family} {ua.browser.version_string}".strip() or "Unknown"

    return {
        "device_type": dtype,
        "device_os": os_info,
        "browser_tool": browser_info,
        "is_attack_tool": False,
        "is_bot": bool(ua.is_bot),
    }


def _query_p0f_socket(ip: str, sock_path: str = "/var/run/p0f.sock") -> str:
    """Optional Linux p0f passive OS lookup; returns empty string when unavailable."""
    if not ip or not hasattr(socket, "AF_UNIX") or not os.path.exists(sock_path):
        return ""
    try:
        packed_ip = socket.inet_aton(ip)
        query = struct.pack("<IB16s", 0x50304601, 4, packed_ip.ljust(16, b"\x00"))
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(0.3)
            s.connect(sock_path)
            s.sendall(query)
            resp = s.recv(232)
        if len(resp) >= 160:
            magic, status = struct.unpack("<II", resp[:8])
            if magic == 0x50304602 and status == 0x10:
                os_name = resp[64:96].split(b"\x00", 1)[0].decode("utf-8", errors="ignore")
                os_flavor = resp[96:128].split(b"\x00", 1)[0].decode("utf-8", errors="ignore")
                if os_name:
                    return f"{os_name} {os_flavor}".strip()
    except Exception:
        pass
    return ""


def fingerprint_packet(ttl: int = None, tcp_window: int = None, src_ip: str = None) -> dict:
    p0f_os = _query_p0f_socket(src_ip)
    if p0f_os:
        return {"device_os": p0f_os, "browser_tool": "Raw Flow (p0f)", "method": "p0f"}

    if ttl is None:
        return {"device_os": "Unknown", "browser_tool": "Raw Flow", "method": "TTL/Window"}
    if ttl <= 64:
        os_guess = "Linux / Android / macOS (TTL<=64)"
    elif ttl <= 128:
        os_guess = "Windows (TTL<=128)"
    else:
        os_guess = "Network Device / Solaris (TTL>128)"

    win_note = f", Win={tcp_window}" if tcp_window is not None else ""
    return {
        "device_os": f"{os_guess}{win_note}",
        "browser_tool": "Raw Network Packet",
        "method": "TTL/Window heuristic",
    }


if __name__ == "__main__":
    print(
        "Chrome UA ->",
        fingerprint_user_agent(
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0.0.0"
        ),
    )
    print("SQLMap UA ->", fingerprint_user_agent("sqlmap/1.7.11#stable"))
    print("TTL=64 ->", fingerprint_packet(ttl=64, tcp_window=64240))
