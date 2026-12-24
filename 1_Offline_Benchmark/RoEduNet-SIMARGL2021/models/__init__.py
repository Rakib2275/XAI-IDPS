"""Model registry for RoEduNet-SIMARGL2021 offline benchmark."""

from .lightgbm_model import build_lightgbm_model, train_lightgbm
from .random_forest_model import build_random_forest_model, train_random_forest
from .xgboost_model import build_xgboost_model, train_xgboost

MODEL_BUILDERS = {
    "LightGBM": build_lightgbm_model,
    "RandomForest": build_random_forest_model,
    "XGBoost": build_xgboost_model,
}

MODEL_TRAINERS = {
    "LightGBM": train_lightgbm,
    "RandomForest": train_random_forest,
    "XGBoost": train_xgboost,
}

__all__ = [
    "MODEL_BUILDERS",
    "MODEL_TRAINERS",
    "build_lightgbm_model",
    "build_random_forest_model",
    "build_xgboost_model",
    "train_lightgbm",
    "train_random_forest",
    "train_xgboost",
]
