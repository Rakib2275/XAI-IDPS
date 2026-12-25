"""Runtime configuration, paths, rate-limit, and response thresholds."""

import os
from dotenv import load_dotenv

LIVE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(LIVE_DIR, ".."))

load_dotenv(os.path.join(ROOT_DIR, ".env"))

DATA_DIR = os.path.join(ROOT_DIR, "data")
SAVED_MODELS_DIR = os.path.join(ROOT_DIR, "saved_models")
LOGS_DIR = os.path.join(ROOT_DIR, "logs")
QUARANTINE_DIR = os.path.join(ROOT_DIR, "quarantine")

os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(QUARANTINE_DIR, exist_ok=True)

MODEL_PATH = os.path.join(SAVED_MODELS_DIR, "cicids2017_lightgbm_top15.pkl")
ENCODER_PATH = os.path.join(SAVED_MODELS_DIR, "label_encoder.pkl")
TOP15_PATH = os.path.join(SAVED_MODELS_DIR, "top15_features.json")
BACKGROUND_CSV_PATH = os.path.join(SAVED_MODELS_DIR, "cicids2017_shap_background.csv")
DEMO_SAMPLES_PATH = os.path.join(SAVED_MODELS_DIR, "demo_test_samples.csv")

GEOIP_DB_PATH = os.path.join(DATA_DIR, "geoip", "GeoLite2-City.mmdb")
GEOIP_ASN_PATH = os.path.join(DATA_DIR, "geoip", "GeoLite2-ASN.mmdb")
YARA_RULES_PATH = os.path.join(DATA_DIR, "yara_rules", "malware_rules.yar")
DB_PATH = os.path.join(LOGS_DIR, "alerts.db")

AUTO_BLOCK_THRESHOLD = 0.95
HITL_THRESHOLD = 0.70
HUMAN_REVIEW_THRESHOLD = HITL_THRESHOLD

RATE_LIMIT_MAX_REQ = 25
RATE_LIMIT_WINDOW_S = 10

BLOCK_MODE = os.getenv("BLOCK_MODE", "SANDBOX").strip().upper()
VIRUSTOTAL_API_KEY = os.getenv("VIRUSTOTAL_API_KEY", "").strip()
ABUSEIPDB_API_KEY = os.getenv("ABUSEIPDB_API_KEY", "").strip()


def response_tier(confidence: float) -> str:
    """Return the configured response tier for a confidence in [0, 1]."""
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0.0 and 1.0")
    if confidence >= AUTO_BLOCK_THRESHOLD:
        return "auto"
    if confidence >= HITL_THRESHOLD:
        return "human_review"
    return "monitor"
