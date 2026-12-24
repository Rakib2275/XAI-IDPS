"""Efficiency benchmark: SHAP TreeExplainer vs. LIME local & batch latency."""

import os
import sys
import time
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
    make_predict_proba_fn,
    build_lime_explainer,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lime-local-runs", type=int, default=5)
    parser.add_argument("--lime-batch-sizes", type=int, nargs="+", default=[20, 50])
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

        print(f"\n=== Efficiency Benchmark: {dname} (eval rows={len(X_eval)}) ===")
        lime_exp = build_lime_explainer(X_bg, feat_names, class_names, random_state=42)

        for model_name, model in bundle["models"].items():
            print(f"  -> Model: {model_name}")
            shap_exp = shap.TreeExplainer(model)

            _ = compute_shap_values(shap_exp, X_eval.iloc[[0]])

            local_n = min(10, len(X_eval))
            t0 = time.perf_counter()
            for i in range(local_n):
                _ = compute_shap_values(shap_exp, X_eval.iloc[[i]])
            shap_local_ms = ((time.perf_counter() - t0) / local_n) * 1000.0
            rows.append(
                {
                    "Dataset": dname,
                    "Model": model_name,
                    "Method": "SHAP",
                    "Scope": "Local (1 sample)",
                    "N_Samples": 1,
                    "Total_Time_s": round(shap_local_ms / 1000.0, 5),
                    "Avg_ms_per_Sample": round(shap_local_ms, 3),
                    "Est_1000_Samples_min": round((shap_local_ms * 1000.0) / 60000.0, 4),
                }
            )

            for n in [100, 500, 1000]:
                actual_n = min(n, len(X_eval))
                X_sub = X_eval.sample(n=actual_n, random_state=42)
                t0 = time.perf_counter()
                _ = compute_shap_values(shap_exp, X_sub)
                elapsed = time.perf_counter() - t0
                avg_ms = (elapsed / actual_n) * 1000.0
                rows.append(
                    {
                        "Dataset": dname,
                        "Model": model_name,
                        "Method": "SHAP",
                        "Scope": f"Batch ({actual_n})",
                        "N_Samples": actual_n,
                        "Total_Time_s": round(elapsed, 4),
                        "Avg_ms_per_Sample": round(avg_ms, 3),
                        "Est_1000_Samples_min": round((avg_ms * 1000.0) / 60000.0, 4),
                    }
                )

            pred_fn = make_predict_proba_fn(model, feat_names)
            ln = min(args.lime_local_runs, len(X_eval))
            t0 = time.perf_counter()
            for i in range(ln):
                _ = lime_exp.explain_instance(
                    X_eval.iloc[i].values,
                    pred_fn,
                    num_features=len(feat_names),
                    top_labels=1,
                    num_samples=args.lime_num_samples,
                )
            lime_local_ms = ((time.perf_counter() - t0) / ln) * 1000.0
            rows.append(
                {
                    "Dataset": dname,
                    "Model": model_name,
                    "Method": "LIME",
                    "Scope": "Local (1 sample)",
                    "N_Samples": 1,
                    "Total_Time_s": round(lime_local_ms / 1000.0, 4),
                    "Avg_ms_per_Sample": round(lime_local_ms, 2),
                    "Est_1000_Samples_min": round((lime_local_ms * 1000.0) / 60000.0, 2),
                }
            )

            for n in args.lime_batch_sizes:
                actual_n = min(n, len(X_eval))
                X_sub = X_eval.sample(n=actual_n, random_state=42)
                t0 = time.perf_counter()
                for i in range(actual_n):
                    _ = lime_exp.explain_instance(
                        X_sub.iloc[i].values,
                        pred_fn,
                        num_features=len(feat_names),
                        top_labels=1,
                        num_samples=args.lime_num_samples,
                    )
                elapsed = time.perf_counter() - t0
                avg_ms = (elapsed / actual_n) * 1000.0
                rows.append(
                    {
                        "Dataset": dname,
                        "Model": model_name,
                        "Method": "LIME",
                        "Scope": f"Batch ({actual_n})",
                        "N_Samples": actual_n,
                        "Total_Time_s": round(elapsed, 3),
                        "Avg_ms_per_Sample": round(avg_ms, 2),
                        "Est_1000_Samples_min": round((avg_ms * 1000.0) / 60000.0, 2),
                    }
                )

            print(f"     SHAP local={shap_local_ms:.2f} ms | LIME local={lime_local_ms:.1f} ms")

    df = pd.DataFrame(rows)
    out_csv = os.path.join(TABLES_DIR, "xai_efficiency_results.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")
    print(df.to_string(index=False))

    local_df = df[df["N_Samples"] == 1].copy()
    datasets = local_df["Dataset"].unique()
    fig, axes = plt.subplots(
        1, len(datasets), figsize=(6.2 * len(datasets), 4.8), squeeze=False
    )
    for ax, dname in zip(axes[0], datasets):
        sub = local_df[local_df["Dataset"] == dname]
        piv = sub.pivot(index="Model", columns="Method", values="Avg_ms_per_Sample")
        piv.plot(
            kind="bar",
            ax=ax,
            color=["#D97706", "#0F766E"],
            edgecolor="#0F172A",
            linewidth=0.6,
        )
        ax.set_yscale("log")
        ax.set_title(
            f"{dname} — Local Latency (ms/alert, log scale)",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_ylabel("Average Latency (ms)")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=0)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.1f", fontsize=8, padding=3)

    plt.tight_layout()
    out_png = os.path.join(FIGURES_DIR, "xai_efficiency_comparison.png")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
