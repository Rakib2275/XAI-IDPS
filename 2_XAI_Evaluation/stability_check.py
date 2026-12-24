"""Stability Check: N=3 repeated runs Top-k overlap (Local & Global)."""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, EVAL_DIR)

from xai_common import (
    DATASETS,
    TABLES_DIR,
    FIGURES_DIR,
    load_dataset_bundle,
    compute_shap_values,
    shap_global_importance,
    make_predict_proba_fn,
    build_lime_explainer,
    lime_global_importance,
)


def intersection_score(run_sets, k: int) -> float:
    common = set.intersection(*run_sets)
    return len(common) / max(1, k)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--shap-n", type=int, default=300)
    parser.add_argument("--lime-n", type=int, default=25)
    parser.add_argument("--lime-num-samples", type=int, default=1000)
    args = parser.parse_args()

    rows = []

    for key in DATASETS:
        bundle = load_dataset_bundle(key)
        if not bundle:
            continue

        dname = bundle["display_name"]
        X_bg, X_eval = bundle["X_bg"], bundle["X_eval"]
        feat_names = bundle["feature_names"]
        class_names = bundle["class_names"]
        k = min(args.top_k, len(feat_names) - 1)

        local_idx = 0
        if bundle["has_true_labels"] and "Normal" in class_names:
            norm_id = class_names.index("Normal")
            atk_indices = np.where(bundle["y_eval"] != norm_id)[0]
            if len(atk_indices) > 0:
                local_idx = int(atk_indices[0])
        x_local_df = X_eval.iloc[[local_idx]]
        x_local_arr = x_local_df.iloc[0].values

        print(f"\n=== Stability Check (N={args.runs}, top-k={k}): {dname} ===")

        for model_name, model in bundle["models"].items():
            print(f"  -> {model_name}...")
            shap_exp = shap.TreeExplainer(model)
            pred_fn = make_predict_proba_fn(model, feat_names)

            shap_local_sets = []
            lime_local_sets = []
            for r in range(args.runs):
                sv = compute_shap_values(shap_exp, x_local_df)
                s_imp = shap_global_importance(sv, len(class_names))
                shap_local_sets.append(set(np.argsort(s_imp)[::-1][:k]))

                lime_exp = build_lime_explainer(
                    X_bg, feat_names, class_names, random_state=100 + r
                )
                exp = lime_exp.explain_instance(
                    x_local_arr,
                    pred_fn,
                    num_features=len(feat_names),
                    top_labels=1,
                    num_samples=args.lime_num_samples,
                )
                cls_id = exp.top_labels[0]
                ranked = sorted(
                    exp.local_exp[cls_id], key=lambda x: abs(x[1]), reverse=True
                )
                lime_local_sets.append(set(idx for idx, _ in ranked[:k]))

            shap_global_sets = []
            lime_global_sets = []
            for r in range(args.runs):
                seed = 42 + r * 17
                X_shap_sub = X_eval.sample(
                    n=min(args.shap_n, len(X_eval)), random_state=seed
                )
                sv_g = compute_shap_values(shap_exp, X_shap_sub)
                g_imp = shap_global_importance(sv_g, len(class_names))
                shap_global_sets.append(set(np.argsort(g_imp)[::-1][:k]))

                X_lime_sub = X_eval.sample(
                    n=min(args.lime_n, len(X_eval)), random_state=seed
                )
                lime_exp_g = build_lime_explainer(
                    X_bg, feat_names, class_names, random_state=seed
                )
                l_imp = lime_global_importance(
                    model,
                    lime_exp_g,
                    X_lime_sub,
                    feat_names,
                    num_samples=args.lime_num_samples,
                )
                lime_global_sets.append(set(np.argsort(l_imp)[::-1][:k]))

            for method, scope, rsets in [
                ("SHAP", "Local", shap_local_sets),
                ("LIME", "Local", lime_local_sets),
                ("SHAP", "Global", shap_global_sets),
                ("LIME", "Global", lime_global_sets),
            ]:
                score = intersection_score(rsets, k)
                rows.append(
                    {
                        "Dataset": dname,
                        "Model": model_name,
                        "Method": method,
                        "Scope": scope,
                        "Top_k": k,
                        "Runs": args.runs,
                        "Stability": round(score, 4),
                        "Common_Features": ", ".join(
                            feat_names[i] for i in sorted(set.intersection(*rsets))
                        ),
                    }
                )

    df = pd.DataFrame(rows)
    out_csv = os.path.join(TABLES_DIR, "xai_stability_results.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")
    print(df[["Dataset", "Model", "Method", "Scope", "Stability"]].to_string(index=False))

    datasets = df["Dataset"].unique()
    fig, axes = plt.subplots(
        1,
        len(datasets),
        figsize=(6.5 * len(datasets), 4.6),
        squeeze=False,
        sharey=True,
    )
    for ax, dname in zip(axes[0], datasets):
        sub = df[df["Dataset"] == dname].copy()
        sub["Tag"] = sub["Method"] + " (" + sub["Scope"] + ")"
        piv = sub.pivot(index="Model", columns="Tag", values="Stability")
        piv.plot(kind="bar", ax=ax, edgecolor="#0F172A", linewidth=0.5)
        ax.set_title(
            f"{dname} — Stability (N={args.runs}, Top-{args.top_k})",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Stability Score (0–1)")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=0)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=7.5, loc="lower left")

    plt.tight_layout()
    out_png = os.path.join(FIGURES_DIR, "xai_stability_comparison.png")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
