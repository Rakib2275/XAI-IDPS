"""Global SHAP TreeExplainer feature selection for RoEduNet-SIMARGL2021."""

import os
import sys
import json
import time
import pandas as pd
import shap

BENCH_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

from utils import extract_shap_mean_abs, save_shap_plots


def select_top_k_shap_features(
    lgb_model,
    X_test,
    class_names,
    tables_dir,
    figures_dir,
    save_dir,
    top_k=15,
    sample_size=2000,
    random_state=42,
):
    """Run SHAP TreeExplainer on LightGBM, save ranking + plots, and return top_k features."""
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)

    t_shap = time.perf_counter()
    X_shap = X_test.sample(n=min(sample_size, len(X_test)), random_state=random_state)
    explainer = shap.TreeExplainer(lgb_model)
    shap_values = explainer.shap_values(X_shap)

    mean_abs = extract_shap_mean_abs(shap_values)
    importance_df = (
        pd.DataFrame({"Feature": X_test.columns, "Mean_Abs_SHAP": mean_abs})
        .sort_values("Mean_Abs_SHAP", ascending=False)
        .reset_index(drop=True)
    )
    importance_df.to_csv(
        os.path.join(tables_dir, "simargl2021_shap_ranking.csv"), index=False
    )

    k = min(top_k, X_test.shape[1])
    top_features = importance_df["Feature"].head(k).tolist()
    with open(os.path.join(save_dir, "simargl2021_top15_features.json"), "w") as f:
        json.dump(top_features, f, indent=2)

    save_shap_plots(
        shap_values,
        X_shap,
        class_names,
        "RoEduNet-SIMARGL2021",
        figures_dir,
        max_display=k,
    )
    elapsed_s = round(time.perf_counter() - t_shap, 2)
    return top_features, importance_df, elapsed_s
