"""XGBoost classifier builder and training helper for CICIDS-2017."""

import time
import xgboost as xgb
from sklearn.utils.class_weight import compute_sample_weight


def build_xgboost_model(
    n_estimators=150,
    learning_rate=0.1,
    max_depth=8,
    tree_method="hist",
    random_state=42,
):
    """Create a configured XGBoost classifier."""
    return xgb.XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        tree_method=tree_method,
        eval_metric="mlogloss",
        n_jobs=-1,
        random_state=random_state,
    )


def train_xgboost(X_train, y_train, sample_weights=None, **kwargs):
    """Instantiate and fit XGBoost with balanced sample weights, returning (model, train_time_s)."""
    model = build_xgboost_model(**kwargs)
    if sample_weights is None:
        sample_weights = compute_sample_weight("balanced", y_train)
    t0 = time.perf_counter()
    model.fit(X_train, y_train, sample_weight=sample_weights)
    train_s = time.perf_counter() - t0
    return model, train_s
