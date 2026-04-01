from typing import Any

import numpy as np
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score


def evaluate_clustering(X: np.ndarray, labels: np.ndarray, inertia: float | None = None) -> dict[str, Any]:
    """Compute clustering metrics while safely handling invalid cluster layouts."""
    labels = np.asarray(labels)
    unique_labels = np.unique(labels)
    valid_cluster_count = 1 < len(unique_labels) < len(labels)

    metrics: dict[str, Any] = {
        "inertia": inertia,
        "silhouette": np.nan,
        "calinski_harabasz": np.nan,
        "davies_bouldin": np.nan,
        "n_clusters": int(len(unique_labels)),
    }

    if valid_cluster_count:
        metrics["silhouette"] = float(silhouette_score(X, labels))
        metrics["calinski_harabasz"] = float(calinski_harabasz_score(X, labels))
        metrics["davies_bouldin"] = float(davies_bouldin_score(X, labels))

    return metrics
