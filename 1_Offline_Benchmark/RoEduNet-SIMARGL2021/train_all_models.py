"""CLI orchestrator for RoEduNet-SIMARGL2021 offline benchmark using separated modules."""

import os
import sys
import joblib

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from data_cleaning import load_and_clean_simargl, split_simargl_data
from models import MODEL_TRAINERS
from feature_selection import select_top_k_shap_features
from evaluation import evaluate_and_record, export_benchmark_artifacts

DATA_DIR = os.path.join(ROOT_DIR, "data", "RoEduNet-SIMARGL2021")
SAVE_DIR = os.path.join(ROOT_DIR, "saved_models")
TABLES_DIR = os.path.join(ROOT_DIR, "results", "tables")
FIGURES_DIR = os.path.join(ROOT_DIR, "results", "figures")


def main():
    for d in (SAVE_DIR, TABLES_DIR, FIGURES_DIR):
        os.makedirs(d, exist_ok=True)

    print("[1/5] Loading and cleaning RoEduNet-SIMARGL2021 CSV files...")
    X, y, _, _, class_names, summary = load_and_clean_simargl(
        DATA_DIR, save_dir=SAVE_DIR
    )
    print(
        f"Files: {summary['files_count']} ({summary['total_gb']} GB) | "
        f"Clean rows: {summary['clean_rows']:,} | Features: {summary['num_features']} | RAM: {summary['ram_mb']} MB"
    )
    print("Classes:", class_names, "| Counts:", summary["class_counts"])

    X_train, X_test, y_train, y_test = split_simargl_data(X, y)

    all_results, all_reports, trained_all_models = [], [], {}

    print("\n[2/5] Training 3 models on ALL features...")
    for name, trainer in MODEL_TRAINERS.items():
        print(f"  -> Training {name} (All {X.shape[1]} features)...")
        model, train_s = trainer(X_train, y_train, num_classes=len(class_names))
        metrics, rep_block = evaluate_and_record(
            model,
            X_test,
            y_test,
            class_names,
            train_s,
            name,
            f"All ({X.shape[1]})",
            "all",
            FIGURES_DIR,
        )
        all_results.append(metrics)
        all_reports.append(rep_block)
        trained_all_models[name] = model
        print(
            f"     Acc={metrics['Accuracy']} | F1={metrics['F1_W']} | "
            f"FPR={metrics['FPR_Pct']}% | Time={metrics['Train_Time_s']}s"
        )

    print("\n[3/5] Running SHAP TreeExplainer on LightGBM (2,000 test samples)...")
    top_15, _, shap_s = select_top_k_shap_features(
        trained_all_models["LightGBM"],
        X_test,
        class_names,
        TABLES_DIR,
        FIGURES_DIR,
        SAVE_DIR,
        top_k=15,
    )
    print(f"SHAP completed in {shap_s}s | Top-{len(top_15)} Features: {top_15}")

    print(f"\n[4/5] Retraining 3 models on Top-{len(top_15)} SHAP features...")
    X_train_15 = X_train[top_15]
    X_test_15 = X_test[top_15]

    for name, trainer in MODEL_TRAINERS.items():
        print(f"  -> Training {name} (Top-{len(top_15)})...")
        model, train_s = trainer(X_train_15, y_train, num_classes=len(class_names))
        metrics, rep_block = evaluate_and_record(
            model,
            X_test_15,
            y_test,
            class_names,
            train_s,
            name,
            f"Top-{len(top_15)} SHAP",
            "top15",
            FIGURES_DIR,
        )
        all_results.append(metrics)
        all_reports.append(rep_block)
        joblib.dump(model, os.path.join(SAVE_DIR, f"simargl2021_{name.lower()}_top15.pkl"))
        print(
            f"     Acc={metrics['Accuracy']} | F1={metrics['F1_W']} | "
            f"FPR={metrics['FPR_Pct']}% | Time={metrics['Train_Time_s']}s"
        )

    print("\n[5/5] Saving benchmark CSV, reports, and background sample...")
    results_df = export_benchmark_artifacts(
        all_results, all_reports, X_train_15, TABLES_DIR, SAVE_DIR
    )
    print("\nDone! Summary Table:")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
