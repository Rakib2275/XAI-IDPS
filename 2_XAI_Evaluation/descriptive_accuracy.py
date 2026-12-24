"""Descriptive Accuracy: accuracy drop curve & AUC when masking Top-k features."""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import accuracy_score, auc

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
)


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
        n_feats = len(feat_names)
        medians = X_bg.median()

        step = max(1, n_feats // 5)
        k_steps = list(range(0, n_feats, step))
        if k_steps[-1] > n_feats - 1:
            k_steps = k_steps[:-1]

        X_shap_sample = X_eval.sample(n=min(args.shap_n, len(X_eval)), random_state=42)
        X_lime_sample = X_eval.sample(n=min(args.lime_n, len(X_eval)), random_state=42)
        lime_exp = build_lime_explainer(X_bg, feat_names, class_names, random_state=42)

        print(f"\n=== Descriptive Accuracy: {dname} (steps={k_steps}) ===")
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
        colors = {"LightGBM": "#0F766E", "RandomForest": "#2563EB", "XGBoost": "#D97706"}

        for model_name, model in bundle["models"].items():
            y_ref = (
                bundle["y_eval"] if bundle["has_true_labels"] else model.predict(X_eval)
            )
            print(
                f"  -> {model_name} (SHAP on {len(X_shap_sample)}, LIME on {len(X_lime_sample)})..."
            )

            shap_vals = compute_shap_values(shap.TreeExplainer(model), X_shap_sample)
            shap_scores = shap_global_importance(shap_vals, len(class_names))

            lime_scores = lime_global_importance(
                model,
                lime_exp,
                X_lime_sample,
                feat_names,
                num_samples=args.lime_num_samples,
            )

            for ax, (method, scores) in zip(
                axes, [("SHAP", shap_scores), ("LIME", lime_scores)]
            ):
                ranked_idx = np.argsort(scores)[::-1]
                accs = []
                for k in k_steps:
                    X_mod = X_eval.copy()
                    if k > 0:
                        drop_cols = [feat_names[i] for i in ranked_idx[:k]]
                        for col in drop_cols:
                            X_mod[col] = medians[col]
                    y_pred = model.predict(X_mod)
                    acc = accuracy_score(y_ref, y_pred)
                    accs.append(acc)
                    curve_rows.append(
                        {
                            "Dataset": dname,
                            "Model": model_name,
                            "Method": method,
                            "Removed_k": k,
                            "Accuracy": round(acc, 5),
                        }
                    )

                x_norm = np.array(k_steps) / max(1, k_steps[-1])
                curve_auc = float(auc(x_norm, accs))
                auc_rows.append(
                    {
                        "Dataset": dname,
                        "Model": model_name,
                        "Method": method,
                        "Start_Acc": round(accs[0], 5),
                        "End_Acc": round(accs[-1], 5),
                        "Drop": round(accs[0] - accs[-1], 5),
                        "AUC": round(curve_auc, 5),
                    }
                )
                ax.plot(
                    k_steps,
                    accs,
                    marker="o",
                    linewidth=2.0,
                    color=colors.get(model_name, "#334155"),
                    label=f"{model_name} (AUC={curve_auc:.3f})",
                )

        for ax, method in zip(axes, ["SHAP", "LIME"]):
            ax.set_title(
                f"{dname} — {method} Descriptive Accuracy",
                fontsize=11,
                fontweight="bold",
            )
            ax.set_xlabel("Top-k Important Features Masked")
            ax.grid(linestyle="--", alpha=0.4)
            ax.legend(fontsize=8.5)
        axes[0].set_ylabel(
            "Accuracy (vs. Ref Label)"
            if bundle["has_true_labels"]
            else "Prediction Fidelity"
        )

        plt.tight_layout()
        out_png = os.path.join(FIGURES_DIR, f"xai_descriptive_accuracy_{key}.png")
        fig.savefig(out_png, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved plot: {out_png}")

    c_df = pd.DataFrame(curve_rows)
    a_df = pd.DataFrame(auc_rows)
    c_df.to_csv(os.path.join(TABLES_DIR, "xai_descriptive_accuracy.csv"), index=False)
    a_df.to_csv(
        os.path.join(TABLES_DIR, "xai_descriptive_accuracy_auc.csv"), index=False
    )
    print("\nSummary (Lower AUC / Larger Drop = stronger faithfulness):")
    print(a_df.to_string(index=False))


if __name__ == "__main__":
    main()
