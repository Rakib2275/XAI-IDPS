"""Protected Sandbox Web App with 403 blocklist middleware + DoS rate limiter."""

import os
import sys
import time
from collections import defaultdict, deque
from flask import Flask, request, jsonify

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LIVE_DIR = os.path.join(ROOT_DIR, "3_Live_XAI_IDPS")
if LIVE_DIR not in sys.path:
    sys.path.insert(0, LIVE_DIR)

from database import is_ip_blocked
from pipeline import XAIIDPSPipeline

app = Flask(__name__)
pipeline = XAIIDPSPipeline(demo_simulate_geo=True, load_ai=False)

failed_logins = defaultdict(deque)
BRUTE_FORCE_LIMIT = 5
WINDOW_SECONDS = 10


def get_client_ip() -> str:
    return request.headers.get("X-Demo-Client-IP") or request.remote_addr or "127.0.0.1"


@app.before_request
def enforcement_middleware():
    if request.path == "/health":
        return None
    client_ip = get_client_ip()

    if is_ip_blocked(client_ip):
        return (
            jsonify(
                {
                    "error": "Forbidden by XAI-IDPS",
                    "blocked_ip": client_ip,
                    "reason": "IP is on the active blocklist.",
                }
            ),
            403,
        )

    allowed, count = pipeline.rate_limiter.check(client_ip)
    if not allowed:
        res = pipeline.process_http_event(
            source_ip=client_ip,
            path=request.path,
            user_agent=request.headers.get("User-Agent", ""),
            attack_override="DoS",
            confidence_override=0.96,
            extra_reason=f"Rate limit exceeded ({count} requests within {pipeline.rate_limiter.window_seconds}s)",
        )
        return (
            jsonify(
                {
                    "error": "Rate limit exceeded — Auto-blocked by XAI-IDPS",
                    "attack_type": res["attack_type"],
                    "action_taken": res["action_taken"],
                }
            ),
            429,
        )
    return None


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "protected_by": "XAI-IDPS"})


@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Protected Sandbox Web App is running."})


@app.route("/search", methods=["GET"])
def search():
    q = request.args.get("q", "")
    res = pipeline.process_http_event(
        source_ip=get_client_ip(),
        path="/search",
        payload_text=q,
        user_agent=request.headers.get("User-Agent", ""),
    )
    if res["is_attack"]:
        return (
            jsonify(
                {
                    "status": "blocked",
                    "attack_type": res["attack_type"],
                    "malware_family": res["malware_family"],
                    "action_taken": res["action_taken"],
                    "narrative": res["xai_narrative"],
                }
            ),
            403,
        )
    return jsonify({"status": "ok", "query": q, "results": []})


@app.route("/login", methods=["POST"])
def login():
    client_ip = get_client_ip()
    ua = request.headers.get("User-Agent", "")
    data = request.get_json(silent=True) or {}
    if data.get("username") == "student" and data.get("password") == "SafePass123!":
        return jsonify({"status": "login_success"})

    now = time.time()
    q = failed_logins[client_ip]
    q.append(now)
    while q and now - q[0] > WINDOW_SECONDS:
        q.popleft()

    if len(q) >= BRUTE_FORCE_LIMIT:
        res = pipeline.process_http_event(
            source_ip=client_ip,
            path="/login",
            user_agent=ua,
            attack_override="Brute Force",
            confidence_override=0.97,
            extra_reason=f"{len(q)} failed logins within {WINDOW_SECONDS}s",
        )
        return (
            jsonify(
                {
                    "status": "blocked",
                    "attack_type": res["attack_type"],
                    "action_taken": res["action_taken"],
                }
            ),
            403,
        )
    return jsonify({"status": "invalid_credentials", "attempts": len(q)}), 401


@app.route("/upload", methods=["POST"])
def upload():
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "No file uploaded"}), 400
    file_bytes = f.read()
    res = pipeline.process_http_event(
        source_ip=get_client_ip(),
        path="/upload",
        user_agent=request.headers.get("User-Agent", ""),
        file_bytes=file_bytes,
        filename=f.filename,
        check_vt=False,
    )
    if res["is_attack"]:
        return (
            jsonify(
                {
                    "status": "quarantined_and_blocked",
                    "malware_family": res["malware_family"],
                    "action_taken": res["action_taken"],
                    "quarantined_path": res["quarantined_path"],
                }
            ),
            403,
        )
    return jsonify({"status": "accepted", "filename": f.filename})


if __name__ == "__main__":
    print("Starting XAI-IDPS Sandbox Web App on http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
