"""CICIDS-2017 data loading, label mapping, cleaning, and train/test splitting."""

import os
import sys
import glob
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

BENCH_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

from utils import clean_dataframe


def map_cicids_label(label):
    """Map raw CICIDS-2017 attack labels into 7 standardized classes."""
    l = str(label).strip()
    already_mapped = {
        "Normal",
        "DoS",
        "PortScan",
        "Brute Force",
        "Web Attack",
        "Bot",
        "Infiltration",
    }
    if l in already_mapped:
        return l

    l_lower = l.lower()
    if l_lower == "benign":
        return "Normal"
    if "web attack" in l_lower:
        return "Web Attack"
    if "dos" in l_lower or "ddos" in l_lower or "heartbleed" in l_lower:
        return "DoS"
    if "infiltration" in l_lower:
        return "Infiltration"
    if "portscan" in l_lower or "port scan" in l_lower:
        return "PortScan"
    if "patator" in l_lower or "brute force" in l_lower:
        return "Brute Force"
    if "bot" in l_lower:
        return "Bot"
    return "Other"


def get_cicids_csv_files(data_dir, include_plus=False):
    """Return sorted CICIDS-2017 CSV paths, excluding *_plus.csv by default."""
    all_csvs = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if include_plus:
        plus_csvs = [f for f in all_csvs if f.lower().endswith("_plus.csv")]
        return plus_csvs if plus_csvs else all_csvs
    base_csvs = [f for f in all_csvs if not f.lower().endswith("_plus.csv")]
    return base_csvs if base_csvs else all_csvs


def load_and_clean_cicids(data_dir, save_dir=None, include_plus=False):
    """Load CICIDS-2017 CSVs, clean features/labels, encode classes, and return summary."""
    csv_files = get_cicids_csv_files(data_dir, include_plus=include_plus)
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    dfs = [pd.read_csv(f, encoding="latin1", low_memory=False) for f in csv_files]
    raw_df = pd.concat(dfs, ignore_index=True)
    raw_rows, raw_cols = raw_df.shape
    del dfs

    X, y_raw = clean_dataframe(raw_df, label_col="Label", label_mapper=map_cicids_label)
    del raw_df

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    class_names = list(le.classes_)

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        joblib.dump(le, os.path.join(save_dir, "label_encoder.pkl"))

    summary = {
        "files_loaded": [os.path.basename(f) for f in csv_files],
        "raw_rows": int(raw_rows),
        "raw_cols": int(raw_cols),
        "clean_rows": int(X.shape[0]),
        "dropped_rows": int(raw_rows - X.shape[0]),
        "num_features": int(X.shape[1]),
        "feature_names": list(X.columns),
        "ram_mb": round(float(X.memory_usage(deep=True).sum() / 1e6), 2),
        "class_names": class_names,
        "class_counts": y_raw.value_counts().to_dict(),
    }
    return X, y, y_raw, le, class_names, summary


def split_cicids_data(X, y, test_size=0.30, random_state=42):
    """Stratified train/test split for CICIDS-2017."""
    stratify_y = y if np.bincount(y).min() >= 2 else None
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_y
    )
