"""Shared artifact loading and SHAP/LIME helpers for Layer B (2_XAI_Evaluation)."""

import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

warnings.filterwarnings("ignore", category=UserWarning)

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(EVAL_DIR, ".."))
SAVE_DIR = os.path.join(ROOT_DIR, "saved_models")
TABLES_DIR = os.path.join(ROOT_DIR, "results", "tables")
FIGURES_DIR = os.path.join(ROOT_DIR, "results", "figures")

os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

DATASETS = {
    "cicids2017": {
        "display_name": "CICIDS-2017",
        "prefix": "cicids2017",
        "models": {
            "LightGBM": "cicids2017_lightgbm_top15.pkl",
            "RandomForest": "cicids2017_randomforest_top15.pkl",
            "XGBoost": "cicids2017_xgboost_top15.pkl",
        },
        "encoder": "label_encoder.pkl",
        "features": "top15_features.json",
        "background_csv": "cicids2017_shap_background.csv",
        "eval_csv": "demo_test_samples.csv",
        "label_col": "True_Label",
    },
    "simargl2021": {
        "display_name": "RoEduNet-SIMARGL2021",
        "prefix": "simargl2021",
        "models": {
            "LightGBM": "simargl2021_lightgbm_top15.pkl",
            "RandomForest": "simargl2021_randomforest_top15.pkl",
            "XGBoost": "simargl2021_xgboost_top15.pkl",
        },
        "encoder": "simargl2021_label_encoder.pkl",
        "features": "simargl2021_top15_features.json",
        "background_csv": "simargl2021_shap_background.csv",
        "eval_csv": "simargl2021_demo_test_samples.csv",
        "label_col": "True_Label",
    },
}

DATASET_SPECS = DATASETS


def load_dataset_bundle(dataset_key: str):
    """Load saved models, feature names, background sample, and eval data."""
    cfg = DATASETS[dataset_key]
    feat_path = os.path.join(SAVE_DIR, cfg["features"])
    enc_path = os.path.join(SAVE_DIR, cfg["encoder"])
    bg_path = os.path.join(SAVE_DIR, cfg["background_csv"])
    eval_path = os.path.join(SAVE_DIR, cfg["eval_csv"])

    if not os.path.exists(feat_path) or not os.path.exists(enc_path):
        print(
            f"[SKIP] {cfg['display_name']}: missing {cfg['features']} or {cfg['encoder']} in saved_models/"
        )
        return None

    with open(feat_path, "r") as f:
        feature_names = json.load(f)

    le = joblib.load(enc_path)
    class_names = [str(c) for c in le.classes_]

    models = {}
    for model_name, fname in cfg["models"].items():
        mpath = os.path.join(SAVE_DIR, fname)
        if os.path.exists(mpath):
            models[model_name] = joblib.load(mpath)

    if not models:
        print(
            f"[SKIP] {cfg['display_name']}: no matching .pkl model found in saved_models/"
        )
        return None

    if not os.path.exists(bg_path):
        print(
            f"[SKIP] {cfg['display_name']}: missing background CSV ({cfg['background_csv']})"
        )
        return None

    bg_df = pd.read_csv(bg_path)
    X_bg = bg_df[feature_names].astype(np.float32).reset_index(drop=True)

    has_true_labels = False
    y_eval = None
    if os.path.exists(eval_path):
        ev_df = pd.read_csv(eval_path)
        X_eval = ev_df[feature_names].astype(np.float32).reset_index(drop=True)
        if cfg["label_col"] in ev_df.columns:
            raw_y = ev_df[cfg["label_col"]].astype(str).str.strip()
            valid = raw_y.isin(class_names)
            X_eval = X_eval.loc[valid].reset_index(drop=True)
            y_eval = le.transform(raw_y.loc[valid])
            has_true_labels = True
    else:
        print(
            f"[INFO] {cfg['display_name']}: {cfg['eval_csv']} not found; "
            f"using {cfg['background_csv']} (export a held-out test CSV for stricter evaluation)."
        )
        X_eval = X_bg.copy()

    return {
        "key": dataset_key,
        "display_name": cfg["display_name"],
        "models": models,
        "label_encoder": le,
        "class_names": class_names,
        "feature_names": feature_names,
        "X_bg": X_bg,
        "X_eval": X_eval,
        "y_eval": y_eval,
        "has_true_labels": has_true_labels,
    }


def compute_shap_values(explainer, X_df):
    """Handle SHAP version differences safely across tree models."""
    try:
        return explainer.shap_values(X_df)
    except Exception:
        return explainer.shap_values(X_df, check_additivity=False)


def to_shap_class_list(shap_values, n_classes: int):
    """Normalize SHAP output to list of (n_samples, n_features) arrays."""
    if isinstance(shap_values, list):
        return [np.asarray(sv) for sv in shap_values]
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        return [arr[:, :, i] for i in range(arr.shape[2])]
    if arr.ndim == 2 and n_classes == 2:
        return [-arr, arr]
    return [arr]


def shap_global_importance(shap_values, n_classes: int) -> np.ndarray:
    """Mean absolute SHAP value per feature averaged across classes."""
    sv_list = to_shap_class_list(shap_values, n_classes)
    per_class = [np.abs(sv).mean(axis=0) for sv in sv_list]
    return np.mean(per_class, axis=0)


def make_predict_proba_fn(model, feature_names):
    """Preserve DataFrame column names during LIME perturbations."""

    def _predict(arr):
        df = pd.DataFrame(arr, columns=feature_names)
        return model.predict_proba(df)

    return _predict


def build_lime_explainer(X_bg, feature_names, class_names, random_state: int = 42):
    return LimeTabularExplainer(
        training_data=X_bg.values,
        feature_names=feature_names,
        class_names=class_names,
        mode="classification",
        discretize_continuous=True,
        random_state=random_state,
    )


def lime_global_importance(
    model,
    lime_explainer,
    X_sample,
    feature_names,
    num_samples: int = 1000,
) -> np.ndarray:
    """Aggregate absolute LIME local weights (by feature index) across X_sample."""
    n_features = len(feature_names)
    pred_fn = make_predict_proba_fn(model, feature_names)
    totals = np.zeros(n_features, dtype=np.float64)

    for i in range(len(X_sample)):
        row = X_sample.iloc[i].values
        exp = lime_explainer.explain_instance(
            data_row=row,
            predict_fn=pred_fn,
            num_features=n_features,
            top_labels=1,
            num_samples=num_samples,
        )
        cls_idx = exp.top_labels[0]
        for feat_idx, weight in exp.local_exp[cls_idx]:
            totals[feat_idx] += abs(weight)

    return totals / max(1, len(X_sample))


def minmax_normalize(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    s_min, s_max = s.min(), s.max()
    if s_max - s_min < 1e-12:
        return np.zeros_like(s)
    return (s - s_min) / (s_max - s_min)


def load_dataset_artifacts(dataset_name: str, model_name: str = "LightGBM"):
    """Backwards-compatible alias for load_dataset_bundle."""
    key = "cicids2017" if "cicids" in dataset_name.lower() else "simargl2021"
    bundle = load_dataset_bundle(key)
    if bundle is None:
        raise FileNotFoundError(f"Missing artifacts for {dataset_name}")
    model = bundle["models"][model_name]
    y_eval = bundle["y_eval"] if bundle["has_true_labels"] else model.predict(bundle["X_eval"])
    return {
        "model": model,
        "le": bundle["label_encoder"],
        "class_names": bundle["class_names"],
        "features": bundle["feature_names"],
        "bg_df": bundle["X_bg"],
        "X_eval": bundle["X_eval"],
        "y_eval": y_eval,
    }


def extract_local_shap_vector(shap_values, pred_idx: int) -> np.ndarray:
    """Extract 1D SHAP attribution vector for a single sample and predicted class."""
    if isinstance(shap_values, list):
        return np.asarray(shap_values[pred_idx][0], dtype=float)
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        return np.asarray(arr[0, :, pred_idx], dtype=float)
    if arr.ndim == 2:
        return np.asarray(arr[0], dtype=float)
    return np.asarray(arr, dtype=float)
