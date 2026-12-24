"""Random Forest classifier builder and training helper for RoEduNet-SIMARGL2021."""

import time
from sklearn.ensemble import RandomForestClassifier


def build_random_forest_model(
    n_estimators=100,
    max_depth=25,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
):
    """Create a configured Random Forest classifier."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        n_jobs=-1,
        random_state=random_state,
    )


def train_random_forest(X_train, y_train, num_classes=3, **kwargs):
    """Instantiate and fit Random Forest, returning (model, train_time_s)."""
    model = build_random_forest_model(**kwargs)
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    return model, time.perf_counter() - t0
