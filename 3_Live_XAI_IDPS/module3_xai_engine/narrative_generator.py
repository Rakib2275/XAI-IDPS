"""Human-readable plain-English SOC narrative generator."""

FEATURE_GLOSSARY = {
    "dst port": "targeted destination port",
    "destination port": "targeted port",
    "src port": "source port",
    "fwd init win bytes": "initial forward TCP window size",
    "init_win_bytes_forward": "initial forward TCP window size",
    "bwd init win bytes": "initial backward TCP window size",
    "init_win_bytes_backward": "initial backward TCP window size",
    "bwd packet length std": "backward packet length spread",
    "packet length std": "packet length variance/spread",
    "packet length mean": "average packet size",
    "packet length variance": "packet size variance",
    "max packet length": "maximum packet length",
    "bwd packet length mean": "average response packet size",
    "bwd packet length max": "largest response packet size",
    "avg bwd segment size": "average backward segment size",
    "average packet size": "overall average packet size",
    "total length of fwd packet": "total outbound payload bytes",
    "total length of fwd packets": "total outbound payload bytes",
    "total length of bwd packets": "total response payload bytes",
    "subflow fwd bytes": "forward subflow byte volume",
    "subflow bwd bytes": "backward subflow byte volume",
    "total tcp flow time": "total TCP flow duration",
    "flow duration": "connection duration",
    "bwd packets/s": "backward packet rate",
    "syn flag count": "TCP SYN flag count",
    "fin flag count": "TCP FIN flag count",
    "fwd rst flags": "forward TCP RST flags",
}


def _friendly_name(feat: str) -> str:
    return FEATURE_GLOSSARY.get(feat.lower().strip(), feat)


def generate_narrative(
    attack_type: str,
    confidence: float,
    shap_top: list = None,
    geo_profile: dict = None,
    device_info: dict = None,
    malware_info: dict = None,
    action_taken: str = "LOGGED",
    extra_reason: str = None,
) -> str:
    conf_pct = confidence * 100.0
    parts = [f"[{action_taken}] Flagged as {attack_type} ({conf_pct:.1f}% confidence)"]

    if geo_profile:
        ip = geo_profile.get("ip", "Unknown IP")
        country = geo_profile.get("country", "Unknown")
        city = geo_profile.get("city", "Unknown")
        loc = f"{city}, {country}" if city and city != "Unknown" else country
        parts.append(f"from {ip} ({loc})")

    if device_info:
        tool = device_info.get("browser_tool", "Unknown")
        dev_os = device_info.get("device_os", "Unknown")
        if dev_os not in ("Unknown", "Script / CLI"):
            parts.append(f"using {tool} on {dev_os}")
        elif tool != "Unknown":
            parts.append(f"using {tool}")

    sentence = " ".join(parts) + "."

    reasons = []
    if malware_info and malware_info.get("is_malicious"):
        fam = malware_info.get("malware_family") or "Malicious Signature"
        engines = ", ".join(malware_info.get("engines_triggered", [])) or "Scanner"
        reasons.append(f"Payload matched {fam} via {engines}")

    if extra_reason:
        reasons.append(extra_reason)

    if shap_top:
        top3 = shap_top[:3]
        feat_bits = [
            f"{_friendly_name(item['feature'])} ({item['value']:g})"
            for item in top3
        ]
        reasons.append(f"Primary AI indicators: {', '.join(feat_bits)}")

    if reasons:
        sentence += " " + "; ".join(reasons) + "."

    return sentence
