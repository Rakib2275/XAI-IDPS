"""SHAP-based Top-K feature selection package for CICIDS-2017."""

from .shap_selector import select_top_k_shap_features

__all__ = ["select_top_k_shap_features"]
