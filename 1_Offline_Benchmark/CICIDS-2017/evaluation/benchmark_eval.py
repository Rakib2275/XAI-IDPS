"""Evaluation, confusion matrix plotting, and artifact export for CICIDS-2017."""

import os
import sys
import pandas as pd

BENCH_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

from utils import evaluate_model, save_confusion_matrix


def evaluate_and_record(
    model,
    X_test,
    y_test,
    class_names,
    train_time_s,
    model_name,
    feature_set_label,
    tag,
    figures_dir,
):
    """Evaluate a trained model, save its 300-DPI confusion matrix, and return metrics/report."""
    metrics, _, cm, rep = evaluate_model(
        model,
        X_test,
        y_test,
        class_names,
        train_time_s,
        model_name,
        feature_set_label,
    )
    cm_path = os.path.join(
        figures_dir, f"cicids2017_{model_name.lower()}_{tag}_cm.png"
    )
    save_confusion_matrix(
        cm,
        class_names,
        f"CICIDS-2017 | {model_name} ({feature_set_label})",
        cm_path,
    )
    report_block = f"=== {model_name} | {feature_set_label} ===\n{rep}\n"
    return metrics, report_block


def export_benchmark_artifacts(
    all_results,
    all_reports,
    X_train_15,
    X_test_15,
    y_test,
    le,
    tables_dir,
    save_dir,
    bg_samples=500,
    demo_samples=1000,
    random_state=42,
):
    """Save benchmark CSV, classification reports, LIME/SHAP background, and demo CSV."""
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(
        os.path.join(tables_dir, "cicids2017_benchmark_results.csv"), index=False
    )

    with open(
        os.path.join(tables_dir, "cicids2017_classification_reports.txt"), "w"
    ) as f:
        f.write("\n".join(all_reports))

    X_train_15.sample(
        n=min(bg_samples, len(X_train_15)), random_state=random_state
    ).to_csv(os.path.join(save_dir, "cicids2017_shap_background.csv"), index=False)

    demo_df = X_test_15.head(demo_samples).copy()
    demo_df["True_Label"] = le.inverse_transform(y_test[: len(demo_df)])
    demo_df.to_csv(os.path.join(save_dir, "demo_test_samples.csv"), index=False)

    return results_df
