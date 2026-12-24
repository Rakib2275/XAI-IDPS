"""SHAP-based Top-K feature selection package for RoEduNet-SIMARGL2021."""

from .shap_selector import select_top_k_shap_features

__all__ = ["select_top_k_shap_features"]
