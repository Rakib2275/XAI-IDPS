"""Real-time Top-15 AI Inference Engine for XAI-IDPS."""

import os
import sys
import json
import time
import joblib
import numpy as np
import pandas as pd

LIVE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if LIVE_DIR not in sys.path:
    sys.path.insert(0, LIVE_DIR)

from config import MODEL_PATH, ENCODER_PATH, TOP15_PATH


class AIEngine:
    def __init__(
        self,
        model_path: str = MODEL_PATH,
        encoder_path: str = ENCODER_PATH,
        top15_path: str = TOP15_PATH,
    ):
        for p in (model_path, encoder_path, top15_path):
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"Required file missing: {p}\n"
                    "Check saved_models/ or update MODEL_PATH in 3_Live_XAI_IDPS/config.py"
                )

        self.model = joblib.load(model_path)
        self.label_encoder = joblib.load(encoder_path)
        self.class_names = [str(c) for c in self.label_encoder.classes_]

        with open(top15_path, "r") as f:
            self.feature_names = json.load(f)

        self._lower_map = {name.lower().strip(): name for name in self.feature_names}

    def prepare_dataframe(self, feature_dict: dict) -> pd.DataFrame:
        row = {col: 0.0 for col in self.feature_names}
        for k, v in feature_dict.items():
            target = self._lower_map.get(str(k).lower().strip())
            if target is not None:
                try:
                    val = float(v)
                    row[target] = val if np.isfinite(val) else 0.0
                except (TypeError, ValueError):
                    row[target] = 0.0

        return pd.DataFrame([row], columns=self.feature_names).astype(np.float32)

    def predict(self, feature_dict: dict) -> dict:
        t0 = time.perf_counter()
        X_df = self.prepare_dataframe(feature_dict)

        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(X_df)[0]
            class_idx = int(np.argmax(proba))
            confidence = float(proba[class_idx])
            probs_dict = {
                self.class_names[i]: round(float(proba[i]), 5)
                for i in range(len(self.class_names))
            }
        else:
            pred = self.model.predict(X_df)[0]
            class_idx = int(pred)
            confidence = 1.0
            probs_dict = {self.class_names[class_idx]: 1.0}

        attack_type = self.class_names[class_idx]
        is_attack = attack_type.strip().lower() not in ("normal", "benign", "none")
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "attack_type": attack_type,
            "class_idx": class_idx,
            "confidence": confidence,
            "is_attack": is_attack,
            "probabilities": probs_dict,
            "feature_df": X_df,
            "latency_ms": round(latency_ms, 3),
        }


if __name__ == "__main__":
    engine = AIEngine()
    print("Loaded model classes:", engine.class_names)
    print("Loaded features:", engine.feature_names)
    sample = {f: 0.0 for f in engine.feature_names}
    print(
        "Sample prediction:",
        {k: v for k, v in engine.predict(sample).items() if k != "feature_df"},
    )
