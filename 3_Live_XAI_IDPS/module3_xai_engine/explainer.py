"""Live XAI Explainer: fast automatic SHAP + lazy on-demand LIME."""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
import shap

warnings.filterwarnings("ignore", category=UserWarning)

LIVE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if LIVE_DIR not in sys.path:
    sys.path.insert(0, LIVE_DIR)

from config import BACKGROUND_CSV_PATH


class XAIExplainer:
    def __init__(
        self,
        model,
        feature_names: list,
        class_names: list,
        background_csv_path: str = BACKGROUND_CSV_PATH,
    ):
        self.model = model
        self.feature_names = feature_names
        self.class_names = class_names
        self.background_csv_path = background_csv_path

        self.shap_explainer = shap.TreeExplainer(self.model)
        self._lime_explainer = None

    def _normalize_shap_row(self, shap_values, class_idx: int) -> np.ndarray:
        if isinstance(shap_values, list):
            return np.asarray(shap_values[class_idx][0], dtype=np.float64)

        arr = np.asarray(shap_values, dtype=np.float64)
        if arr.ndim == 3:
            return arr[0, :, class_idx]
        if arr.ndim == 2:
            if len(self.class_names) == 2 and class_idx == 0:
                return -arr[0]
            return arr[0]
        return arr.ravel()

    def explain_shap(
        self,
        feature_df: pd.DataFrame,
        class_idx: int = None,
        top_k: int = 5,
    ) -> dict:
        t0 = time.perf_counter()
        if class_idx is None:
            proba = self.model.predict_proba(feature_df)[0]
            class_idx = int(np.argmax(proba))

        try:
            raw_sv = self.shap_explainer.shap_values(feature_df)
        except Exception:
            raw_sv = self.shap_explainer.shap_values(
                feature_df, check_additivity=False
            )

        row_sv = self._normalize_shap_row(raw_sv, class_idx)
        row_vals = feature_df.iloc[0].values

        all_values = {
            self.feature_names[i]: round(float(row_sv[i]), 5)
            for i in range(len(self.feature_names))
        }

        order = np.argsort(np.abs(row_sv))[::-1][:top_k]
        top_features = []
        for idx in order:
            contrib = float(row_sv[idx])
            top_features.append(
                {
                    "feature": self.feature_names[idx],
                    "value": round(float(row_vals[idx]), 4),
                    "contribution": round(contrib, 5),
                    "direction": "increases risk" if contrib >= 0 else "decreases risk",
                }
            )

        return {
            "all_values": all_values,
            "top_features": top_features,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def _get_lime_explainer(self):
        if self._lime_explainer is not None:
            return self._lime_explainer

        from lime.lime_tabular import LimeTabularExplainer

        if not os.path.exists(self.background_csv_path):
            raise FileNotFoundError(
                f"Background CSV missing for LIME: {self.background_csv_path}"
            )

        bg_df = pd.read_csv(self.background_csv_path)
        X_bg = bg_df[self.feature_names].astype(np.float32).values
        self._lime_explainer = LimeTabularExplainer(
            training_data=X_bg,
            feature_names=self.feature_names,
            class_names=self.class_names,
            mode="classification",
            discretize_continuous=True,
            random_state=42,
        )
        return self._lime_explainer

    def explain_lime(
        self,
        feature_df: pd.DataFrame,
        class_idx: int = None,
        num_features: int = 10,
        num_samples: int = 1000,
    ) -> dict:
        t0 = time.perf_counter()
        lime_exp = self._get_lime_explainer()

        if class_idx is None:
            proba = self.model.predict_proba(feature_df)[0]
            class_idx = int(np.argmax(proba))

        def _predict_fn(arr):
            df = pd.DataFrame(arr, columns=self.feature_names)
            return self.model.predict_proba(df)

        exp = lime_exp.explain_instance(
            data_row=feature_df.iloc[0].values,
            predict_fn=_predict_fn,
            num_features=num_features,
            labels=[class_idx],
            num_samples=num_samples,
        )

        items = [
            {"rule": rule, "contribution": round(float(weight), 5)}
            for rule, weight in exp.as_list(label=class_idx)
        ]

        return {
            "top_features": items,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
