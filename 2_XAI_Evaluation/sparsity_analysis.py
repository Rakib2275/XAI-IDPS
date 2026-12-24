"""Sparsity Analysis (Arreche Eq. 5.1): normalized importance <= tau + AUC."""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import auc

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EVAL_DIR)

from xai_common import (
    DATASETS,
    TABLES_DIR,
    FIGURES_DIR,
    load_dataset_bundle,
    compute_shap_values,
    shap_global_importance,
    build_lime_explainer,
    lime_global_importance,
    minmax_normalize,
)

THRESHOLDS = np.round(np.linspace(0.0, 1.0, 11), 2)


def classify_sparsity(score_at_02: float) -> str:
    if score_at_02 >= 0.8:
        return "Great / Perfect"
    if score_at_02 >= 0.4:
        return "Partially Good"
    return "Poor"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shap-n", type=int, default=500)
    parser.add_argument("--lime-n", type=int, default=60)
    parser.add_argument("--lime-num-samples", type=int, default=1000)
    args = parser.parse_args()

    curve_rows = []
    auc_rows = []

    for key in DATASETS:
        bundle = load_dataset_bundle(key)
        if not bundle:
            continue

        dname = bundle["display_name"]
        X_bg, X_eval = bundle["X_bg"], bundle["X_eval"]
        feat_names = bundle["feature_names"]
        class_names = bundle["class_names"]
        total_f = len(feat_names)

        X_shap_sample = X_eval.sample(n=min(args.shap_n, len(X_eval)), random_state=42)
        X_lime_sample = X_eval.sample(n=min(args.lime_n, len(X_eval)), random_state=42)
        lime_exp = build_lime_explainer(X_bg, feat_names, class_names, random_state=42)

        print(f"\n=== Sparsity Analysis (Eq. 5.1): {dname} ===")
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
        colors = {"LightGBM": "#0F766E", "RandomForest": "#2563EB", "XGBoost": "#D97706"}

        for model_name, model in bundle["models"].items():
            print(f"  -> {model_name}...")
            shap_vals = compute_shap_values(shap.TreeExplainer(model), X_shap_sample)
            shap_norm = minmax_normalize(
                shap_global_importance(shap_vals, len(class_names))
            )

            lime_norm = minmax_normalize(
                lime_global_importance(
                    model,
                    lime_exp,
                    X_lime_sample,
                    feat_names,
                    num_samples=args.lime_num_samples,
                )
            )

            for ax, (method, norm_scores) in zip(
                axes, [("SHAP", shap_norm), ("LIME", lime_norm)]
            ):
                sparsity_vals = [
                    float(np.sum(norm_scores <= tau) / total_f) for tau in THRESHOLDS
                ]
                sp_auc = float(auc(THRESHOLDS, sparsity_vals))
                at_02 = sparsity_vals[2]

                for tau, sp in zip(THRESHOLDS, sparsity_vals):
                    curve_rows.append(
                        {
                            "Dataset": dname,
                            "Model": model_name,
                            "Method": method,
                            "Threshold": tau,
                            "Sparsity": round(sp, 5),
                        }
                    )

                auc_rows.append(
                    {
                        "Dataset": dname,
                        "Model": model_name,
                        "Method": method,
                        "Sparsity_at_0.2": round(at_02, 4),
                        "AUC": round(sp_auc, 4),
                        "Rating_Arreche": classify_sparsity(at_02),
                    }
                )

                ax.plot(
                    THRESHOLDS,
                    sparsity_vals,
                    marker="o",
                    linewidth=2.0,
                    color=colors.get(model_name, "#334155"),
                    label=f"{model_name} (AUC={sp_auc:.3f})",
                )

        for ax, method in zip(axes, ["SHAP", "LIME"]):
            ax.set_title(
                f"{dname} — {method} Sparsity Curve", fontsize=11, fontweight="bold"
            )
            ax.set_xlabel("Normalized Importance Threshold (τ)")
            ax.set_ylim(-0.02, 1.05)
            ax.axvline(0.2, color="#94A3B8", linestyle=":", linewidth=1.2)
            ax.grid(linestyle="--", alpha=0.4)
            ax.legend(fontsize=8.5, loc="lower right")
        axes[0].set_ylabel("Sparsity Score")

        plt.tight_layout()
        out_png = os.path.join(FIGURES_DIR, f"xai_sparsity_{key}.png")
        fig.savefig(out_png, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved plot: {out_png}")

    pd.DataFrame(curve_rows).to_csv(
        os.path.join(TABLES_DIR, "xai_sparsity_curves.csv"), index=False
    )
    a_df = pd.DataFrame(auc_rows)
    a_df.to_csv(os.path.join(TABLES_DIR, "xai_sparsity_auc.csv"), index=False)
    print("\nSparsity Summary (Higher AUC / >=0.8 at tau=0.2 = sharper explanations):")
    print(a_df.to_string(index=False))


if __name__ == "__main__":
    main()
