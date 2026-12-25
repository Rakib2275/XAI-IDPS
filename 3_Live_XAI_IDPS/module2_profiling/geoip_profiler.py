"""GeoIP & Threat-Intel Profiler: GeoLite2-City + GeoLite2-ASN + AbuseIPDB."""

import os
import sys
import hashlib
import ipaddress
import requests

LIVE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if LIVE_DIR not in sys.path:
    sys.path.insert(0, LIVE_DIR)

from config import GEOIP_DB_PATH, GEOIP_ASN_PATH, ABUSEIPDB_API_KEY

try:
    import geoip2.database
except ImportError:
    geoip2 = None

DEMO_GEO_LIST = [
    ("185.220.101.1", "Germany", "Frankfurt", 50.1109, 8.6821, "Demo Tor Exit Node"),
    ("103.4.145.10", "Bangladesh", "Dhaka", 23.8103, 90.4125, "Demo BD ISP"),
    ("45.33.32.156", "United States", "Fremont", 37.5485, -121.9886, "Demo Scanner Host"),
    ("198.51.100.42", "Singapore", "Singapore", 1.3521, 103.8198, "Demo Cloud VPS"),
    ("91.189.88.142", "United Kingdom", "London", 51.5072, -0.1276, "Demo EU Host"),
    ("203.0.113.25", "Japan", "Tokyo", 35.6762, 139.6503, "Demo APAC Node"),
]
DEMO_GEO_MAP = {item[0]: item[1:] for item in DEMO_GEO_LIST}


class GeoIPProfiler:
    def __init__(
        self,
        db_path: str = GEOIP_DB_PATH,
        asn_path: str = GEOIP_ASN_PATH,
        abuse_key: str = ABUSEIPDB_API_KEY,
    ):
        self.city_reader = None
        self.asn_reader = None
        self.abuse_key = (
            abuse_key if abuse_key and abuse_key != "your_key_here" else ""
        )

        if geoip2 and os.path.exists(db_path):
            try:
                self.city_reader = geoip2.database.Reader(db_path)
            except Exception as e:
                print(f"[GeoIPProfiler] City DB warning: {e}")

        if geoip2 and os.path.exists(asn_path):
            try:
                self.asn_reader = geoip2.database.Reader(asn_path)
            except Exception:
                self.asn_reader = None

    def _query_abuseipdb(self, ip: str) -> dict:
        if not self.abuse_key:
            return {"abuse_score": 0, "isp": None, "usage_type": "Unknown"}
        try:
            resp = requests.get(
                "https://api.abuseipdb.com/api/v2/check",
                headers={"Key": self.abuse_key, "Accept": "application/json"},
                params={"ipAddress": ip, "maxAgeInDays": 90},
                timeout=5,
            )
            if resp.status_code == 200:
                d = resp.json().get("data", {})
                return {
                    "abuse_score": int(d.get("abuseConfidenceScore", 0)),
                    "isp": d.get("isp"),
                    "usage_type": d.get("usageType", "Unknown"),
                }
        except Exception:
            pass
        return {"abuse_score": 0, "isp": None, "usage_type": "Unknown"}

    def _demo_geo(self, ip: str, tag: str) -> tuple:
        if ip in DEMO_GEO_MAP:
            country, city, lat, lon, isp = DEMO_GEO_MAP[ip]
            return country, city, lat, lon, f"{isp} ({tag})"
        idx = int(hashlib.md5(ip.encode()).hexdigest(), 16) % len(DEMO_GEO_LIST)
        _, country, city, lat, lon, isp = DEMO_GEO_LIST[idx]
        return country, city, lat, lon, f"{isp} ({tag})"

    def profile_ip(self, ip: str, demo_simulate: bool = False) -> dict:
        profile = {
            "ip": ip,
            "country": "Unknown",
            "city": "Unknown",
            "latitude": 0.0,
            "longitude": 0.0,
            "isp": "Unknown",
            "abuse_score": 0,
            "usage_type": "Unknown",
            "is_private": False,
            "simulated_geo": False,
        }

        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            return profile

        if addr.is_private or addr.is_loopback or addr.is_reserved:
            profile["is_private"] = True
            if not demo_simulate:
                profile["country"] = "Local Network"
                profile["city"] = "Loopback/LAN"
                return profile
            country, city, lat, lon, isp = self._demo_geo(ip, "sandbox sim")
            profile.update(
                {
                    "country": country,
                    "city": city,
                    "latitude": lat,
                    "longitude": lon,
                    "isp": isp,
                    "simulated_geo": True,
                }
            )
            return profile

        found_city = False
        if self.city_reader:
            try:
                res = self.city_reader.city(ip)
                profile["country"] = res.country.name or "Unknown"
                profile["city"] = res.city.name or "Unknown"
                if res.location.latitude is not None:
                    profile["latitude"] = float(res.location.latitude)
                    profile["longitude"] = float(res.location.longitude)
                    found_city = True
            except Exception:
                pass

        if self.asn_reader:
            try:
                asn_res = self.asn_reader.asn(ip)
                profile["isp"] = asn_res.autonomous_system_organization or "Unknown"
            except Exception:
                pass

        abuse = self._query_abuseipdb(ip)
        profile["abuse_score"] = abuse["abuse_score"]
        profile["usage_type"] = abuse["usage_type"]
        if profile["isp"] == "Unknown" and abuse.get("isp"):
            profile["isp"] = abuse["isp"]

        if not found_city and demo_simulate:
            country, city, lat, lon, isp = self._demo_geo(
                ip, "fallback - add GeoLite2"
            )
            profile["country"] = country
            profile["city"] = city
            profile["latitude"] = lat
            profile["longitude"] = lon
            if profile["isp"] == "Unknown":
                profile["isp"] = isp
            profile["simulated_geo"] = True

        return profile

    def close(self):
        if self.city_reader:
            self.city_reader.close()
        if self.asn_reader:
            self.asn_reader.close()


if __name__ == "__main__":
    gp = GeoIPProfiler()
    print(
        "City DB loaded:", gp.city_reader is not None, "| ASN DB:", gp.asn_reader is not None
    )
    print("Public 8.8.8.8:", gp.profile_ip("8.8.8.8", demo_simulate=True))
    print("Local 127.0.0.1:", gp.profile_ip("127.0.0.1", demo_simulate=True))
    gp.close()
