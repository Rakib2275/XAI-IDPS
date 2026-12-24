"""Chunked, RAM-safe loading and cleaning for RoEduNet-SIMARGL2021."""

import os
import sys
import glob
from collections import Counter
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

BENCH_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

from utils import DROP_META_COLS, clean_dataframe

SIMARGL_META_COLS = {
    "FLOW_ID",
    "PROTOCOL_MAP",
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    "FIRST_SWITCHED",
    "LAST_SWITCHED",
    "ANALYSIS_TIMESTAMP",
    "TOTAL_FLOWS_EXP",
}


def detect_label_column(columns):
    """Detect label/alert column case-insensitively."""
    candidates = ["label", "alert", "class", "attack", "category", "attack_cat"]
    low_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in low_map:
            return low_map[cand]
    raise KeyError(
        f"No label column found in SIMARGL2021 CSV. Columns: {list(columns)}"
    )


def map_simargl_label(label):
    """Map raw SIMARGL2021 ALERT labels to Normal, DoS, PortScan (or Other)."""
    l = str(label).strip().lower()
    if l in ("normal", "normal flow", "benign", "none", "0"):
        return "Normal"
    if "dos" in l or "denial" in l or "flood" in l:
        return "DoS"
    if "port" in l or "scan" in l:
        return "PortScan"
    return "Other"


def load_and_clean_simargl(
    data_dir,
    save_dir=None,
    chunk_size=250_000,
    max_total_rows=1_500_000,
    random_state=42,
):
    """Stream-sample RoEduNet-SIMARGL2021 CSVs, clean features/labels, and return summary."""
    csv_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    total_bytes = sum(os.path.getsize(f) for f in csv_files)
    est_rows = max(1.0, total_bytes / 120.0)
    sample_frac = min(1.0, (max_total_rows * 1.15) / est_rows)

    head_df = pd.read_csv(csv_files[0], nrows=1000, encoding="latin1", low_memory=False)
    head_df.columns = head_df.columns.str.strip()
    label_col = detect_label_column(head_df.columns)

    alt_labels = {"label", "alert", "class", "attack", "category", "attack_cat"}
    drop_cols = set()
    for col in head_df.columns:
        if col == label_col:
            continue
        if col.lower() in alt_labels or col in DROP_META_COLS or col in SIMARGL_META_COLS:
            drop_cols.add(col)
            continue
        num_ratio = pd.to_numeric(head_df[col], errors="coerce").notna().mean()
        if head_df[col].notna().any() and num_ratio < 0.5:
            drop_cols.add(col)

    X_chunks, y_chunks = [], []
    raw_label_counts = Counter()
    chunk_idx = 0

    for fpath in csv_files:
        for chunk in pd.read_csv(
            fpath, chunksize=chunk_size, encoding="latin1", low_memory=False
        ):
            chunk.columns = chunk.columns.str.strip()
            if label_col not in chunk.columns:
                continue
            if sample_frac < 1.0:
                chunk = chunk.sample(frac=sample_frac, random_state=random_state + chunk_idx)
            chunk_idx += 1

            raw_label_counts.update(
                chunk[label_col].astype(str).str.strip().value_counts().to_dict()
            )
            cols_to_drop = [c for c in drop_cols if c in chunk.columns]
            chunk = chunk.drop(columns=cols_to_drop, errors="ignore")

            X_c, y_c = clean_dataframe(
                chunk, label_col=label_col, label_mapper=map_simargl_label
            )
            if len(X_c) > 0:
                X_chunks.append(X_c)
                y_chunks.append(y_c)

    if not X_chunks:
        raise ValueError(
            "0 rows left after mapping labels. Check raw label names: "
            f"{dict(raw_label_counts)}"
        )

    common_cols = list(X_chunks[0].columns)
    for xc in X_chunks[1:]:
        common_cols = [c for c in common_cols if c in xc.columns]

    X = pd.concat([xc[common_cols] for xc in X_chunks], ignore_index=True)
    y_raw = pd.concat(y_chunks, ignore_index=True)
    del X_chunks, y_chunks

    if len(X) > max_total_rows:
        X, _, y_raw, _ = train_test_split(
            X, y_raw, train_size=max_total_rows, random_state=random_state, stratify=y_raw
        )
        X = X.reset_index(drop=True)
        y_raw = y_raw.reset_index(drop=True)

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    class_names = list(le.classes_)

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        joblib.dump(le, os.path.join(save_dir, "simargl2021_label_encoder.pkl"))

    summary = {
        "files_count": len(csv_files),
        "total_gb": round(total_bytes / 1e9, 2),
        "sample_frac": round(sample_frac, 4),
        "label_col": label_col,
        "dropped_cols": sorted(drop_cols),
        "raw_sampled_labels": dict(raw_label_counts),
        "clean_rows": int(X.shape[0]),
        "num_features": int(X.shape[1]),
        "feature_names": list(X.columns),
        "ram_mb": round(float(X.memory_usage(deep=True).sum() / 1e6), 2),
        "class_names": class_names,
        "class_counts": y_raw.value_counts().to_dict(),
    }
    return X, y, y_raw, le, class_names, summary


def split_simargl_data(X, y, test_size=0.30, random_state=42):
    """Stratified train/test split for RoEduNet-SIMARGL2021."""
    stratify_y = y if np.bincount(y).min() >= 2 else None
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_y
    )
