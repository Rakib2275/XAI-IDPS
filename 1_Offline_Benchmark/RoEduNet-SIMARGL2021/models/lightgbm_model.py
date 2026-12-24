"""LightGBM classifier builder and training helper for RoEduNet-SIMARGL2021."""

import time
import lightgbm as lgb


def build_lightgbm_model(
    n_estimators=150,
    learning_rate=0.1,
    class_weight="balanced",
    random_state=42,
):
    """Create a configured LightGBM classifier."""
    return lgb.LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        class_weight=class_weight,
        n_jobs=-1,
        random_state=random_state,
        verbose=-1,
    )


def train_lightgbm(X_train, y_train, num_classes=3, **kwargs):
    """Instantiate and fit LightGBM, returning (model, train_time_s)."""
    model = build_lightgbm_model(**kwargs)
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    return model, time.perf_counter() - t0
