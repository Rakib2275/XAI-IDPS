"""Safe file/payload quarantine isolation."""

import os
import re
import sys
import shutil
import hashlib
from datetime import datetime

LIVE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if LIVE_DIR not in sys.path:
    sys.path.insert(0, LIVE_DIR)

from config import QUARANTINE_DIR


def _safe_filename(name: str) -> str:
    base = os.path.basename(name or "suspicious_file")
    return re.sub(r"[^a-zA-Z0-9._-]", "_", base)[:64]


def quarantine_file(file_path: str, sha256_hash: str = "") -> str:
    if not file_path or not os.path.exists(file_path):
        return ""
    os.makedirs(QUARANTINE_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = sha256_hash[:10] if sha256_hash else "file"
    dst = os.path.join(
        QUARANTINE_DIR, f"{ts}_{prefix}_{_safe_filename(file_path)}.quarantined"
    )
    shutil.move(file_path, dst)
    try:
        os.chmod(dst, 0o400)
    except OSError:
        pass
    return dst


def quarantine_bytes(data: bytes, original_name: str, sha256_hash: str = "") -> str:
    os.makedirs(QUARANTINE_DIR, exist_ok=True)
    digest = sha256_hash or hashlib.sha256(data).hexdigest()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = os.path.join(
        QUARANTINE_DIR,
        f"{ts}_{digest[:10]}_{_safe_filename(original_name)}.quarantined",
    )
    try:
        with open(dst, "wb") as f:
            f.write(data)
        try:
            os.chmod(dst, 0o400)
        except OSError:
            pass
        return dst
    except OSError:
        return ""
