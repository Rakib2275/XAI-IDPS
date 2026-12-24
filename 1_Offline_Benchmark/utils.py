"""Shared dataset loading, cleaning, evaluation, and SHAP plotting utilities."""

import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    matthews_corrcoef,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

DROP_META_COLS = {
    "Flow ID",
    "Source IP",
    "Src IP",
    "Src IP dec",
    "Destination IP",
    "Dst IP",
    "Dst IP dec",
    "Timestamp",
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    "Attempted Category",
}


def clean_dataframe(df, label_col="Label", label_mapper=None):
    """Strip columns, drop metadata/duplicates, clean Inf/NaN, cast to float32."""
    df = df.copy()
    df.columns = df.columns.str.strip()
    df = df.loc[:, ~df.columns.duplicated()]

    # Find label column case-insensitively
    matched = [c for c in df.columns if c.lower() == label_col.lower()]
    if not matched:
        raise KeyError(
            f"Label column '{label_col}' not found. Available: {list(df.columns[-5:])}"
        )
    actual_label = matched[0]

    # Map & filter labels
    if label_mapper is not None:
        df[actual_label] = df[actual_label].apply(label_mapper)
        df = df[df[actual_label] != "Other"]

    y_raw = df[actual_label].astype(str).str.strip()

    # Drop label + known non-feature metadata columns if present
    cols_to_drop = [actual_label] + [c for c in df.columns if c in DROP_META_COLS]
    X = df.drop(columns=cols_to_drop, errors="ignore")

    # Convert all features to numeric float32 safely
    X = X.apply(pd.to_numeric, errors="coerce")
    X.replace([np.inf, -np.inf], np.nan, inplace=True)

    valid_mask = X.notna().all(axis=1)
    X = X.loc[valid_mask].astype(np.float32)
    y_raw = y_raw.loc[valid_mask]

    return X.reset_index(drop=True), y_raw.reset_index(drop=True)


def compute_fpr_percent(cm, class_names, normal_label="Normal"):
    """Percentage of Normal traffic wrongly flagged as an Attack."""
    if normal_label not in class_names:
        return np.nan
    idx = class_names.index(normal_label)
    total_normal = cm[idx].sum()
    if total_normal == 0:
        return np.nan
    false_positives = total_normal - cm[idx, idx]
    return (false_positives / total_normal) * 100.0


def evaluate_model(
    model,
    X_test,
    y_test,
    class_names,
    train_time_s,
    model_name,
    feature_set,
    normal_label="Normal",
):
    """Evaluate predictions, runtime, FPR, MCC, AUC-ROC, and return report."""
    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    infer_time_s = time.perf_counter() - t0

    acc = accuracy_score(y_test, y_pred)
    bacc = balanced_accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    mcc = matthews_corrcoef(y_test, y_pred)

    auc_roc = np.nan
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)
            if len(class_names) == 2:
                auc_roc = roc_auc_score(y_test, y_proba[:, 1])
            else:
                auc_roc = roc_auc_score(
                    y_test, y_proba, multi_class="ovr", average="weighted"
                )
        except ValueError:
            pass

    labels_idx = list(range(len(class_names)))
    cm = confusion_matrix(y_test, y_pred, labels=labels_idx)
    fpr_pct = compute_fpr_percent(cm, class_names, normal_label=normal_label)
    report_str = classification_report(
        y_test,
        y_pred,
        labels=labels_idx,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    metrics = {
        "Model": model_name,
        "Features": feature_set,
        "Accuracy": round(acc, 5),
        "Balanced_Acc": round(bacc, 5),
        "Precision_W": round(prec, 5),
        "Recall_W": round(rec, 5),
        "F1_W": round(f1, 5),
        "MCC": round(mcc, 5),
        "AUC_ROC": round(auc_roc, 5) if not np.isnan(auc_roc) else None,
        "FPR_Pct": round(fpr_pct, 4) if not np.isnan(fpr_pct) else None,
        "Train_Time_s": round(train_time_s, 2),
        "Infer_Time_s": round(infer_time_s, 3),
    }
    return metrics, y_pred, cm, report_str


def save_confusion_matrix(cm, class_names, title, save_path):
    """Save a 300-DPI row-normalized Confusion Matrix with raw counts."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = (
        np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
        * 100
    )

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm_pct[i, j]:.1f}%\n({cm[i, j]:,})"

    fig, ax = plt.subplots(
        figsize=(max(7, len(class_names) * 1.15), max(6, len(class_names) * 0.95))
    )
    sns.heatmap(
        cm_pct,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Row Percentage (%)"},
        ax=ax,
    )
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=10)
    ax.set_ylabel("True Label", fontsize=10)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def extract_shap_mean_abs(shap_values):
    """Handle both list (older SHAP) and 3D ndarray (newer SHAP) outputs."""
    if isinstance(shap_values, list):
        return np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        return np.abs(arr).mean(axis=(0, 2))
    return np.abs(arr).mean(axis=0)


def to_shap_class_list(shap_values):
    """Convert SHAP output into a list of (n_samples, n_features) arrays."""
    if isinstance(shap_values, list):
        return shap_values
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        return [arr[:, :, i] for i in range(arr.shape[2])]
    return [arr]


def save_shap_plots(
    shap_values, X_sample, class_names, prefix, figures_dir, max_display=15
):
    """Save 300-DPI global SHAP bar chart and beeswarm plot."""
    import shap

    os.makedirs(figures_dir, exist_ok=True)
    sv_list = to_shap_class_list(shap_values)

    # 1. Global stacked importance bar chart
    plt.figure(figsize=(10, 6.5))
    shap.summary_plot(
        sv_list,
        X_sample,
        plot_type="bar",
        class_names=class_names,
        max_display=max_display,
        show=False,
    )
    plt.title(
        f"{prefix} — Top-{max_display} Global SHAP Feature Importance",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(figures_dir, f"{prefix.lower()}_shap_bar.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close("all")

    # 2. Beeswarm plot for 'Normal' class (or class index 0)
    target_cls = "Normal" if "Normal" in class_names else class_names[0]
    cls_idx = class_names.index(target_cls)
    plt.figure(figsize=(10, 6.5))
    shap.summary_plot(
        sv_list[cls_idx],
        X_sample,
        max_display=max_display,
        show=False,
    )
    plt.title(
        f"{prefix} — SHAP Beeswarm ({target_cls} vs. Others)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(figures_dir, f"{prefix.lower()}_shap_beeswarm.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close("all")
