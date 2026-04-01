from pathlib import Path

import numpy as np
import pandas as pd

from services.clustering_service import (
    ClusteringRun,
    run_clara,
    run_clarans,
    run_dbscan,
    run_hierarchical_agglomerative,
    run_hierarchical_divisive,
    run_kmeans,
    run_pam,
    run_som,
)
from utils.data_loader import load_and_prepare_data
from utils.visualization import plot_algorithm_comparison, plot_metric_by_k


def _runs_to_frame(runs: list[ClusteringRun]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for run in runs:
        row: dict[str, object] = {"algorithm": run.algorithm}
        row.update(run.params)
        row.update(run.metrics)
        rows.append(row)
    return pd.DataFrame(rows)


def execute_clustering_workflow(csv_path: str, output_dir: str, max_rows: int | None = 5000) -> pd.DataFrame:
    """Run all clustering methods, evaluate them, and persist artifacts."""
    prepared = load_and_prepare_data(csv_path, max_rows=max_rows)
    X = prepared.scaled_features.to_numpy(dtype=np.float64)

    k_values = list(range(2, 11))
    all_runs: list[ClusteringRun] = []

    all_runs.extend(run_kmeans(X, k_values))
    all_runs.extend(run_pam(X, k_values))
    all_runs.extend(run_clara(X, k_values))
    all_runs.extend(run_clarans(X, k_values))
    all_runs.extend(run_hierarchical_agglomerative(X, k_values))
    all_runs.extend(run_hierarchical_divisive(X, k_values))
    all_runs.extend(run_dbscan(X, eps_values=[0.3, 0.5, 0.7, 1.0], min_samples_values=[3, 5, 10]))
    all_runs.extend(run_som(X, k_values))

    metrics_df = _runs_to_frame(all_runs)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_csv = out_dir / "clustering_metrics.csv"
    metrics_df.to_csv(metrics_csv, index=False)

    plot_metric_by_k(metrics_df, "silhouette", out_dir / "silhouette_by_k.png")
    plot_metric_by_k(metrics_df, "calinski_harabasz", out_dir / "calinski_harabasz_by_k.png")
    plot_metric_by_k(metrics_df, "davies_bouldin", out_dir / "davies_bouldin_by_k.png")
    plot_metric_by_k(metrics_df, "inertia", out_dir / "inertia_by_k.png")
    plot_algorithm_comparison(metrics_df, "silhouette", out_dir / "best_silhouette_by_algorithm.png")

    valid = metrics_df.dropna(subset=["silhouette"]).sort_values("silhouette", ascending=False)
    summary_txt = out_dir / "summary.txt"
    if valid.empty:
        summary_txt.write_text("No valid silhouette score was produced.\n")
    else:
        best = valid.iloc[0]
        params: dict[str, object] = {}
        excluded = {"algorithm", "inertia", "silhouette", "calinski_harabasz", "davies_bouldin", "n_clusters"}
        for key in best.index:
            if key in excluded:
                continue
            value = best[key]
            if pd.isna(value):
                continue
            if isinstance(value, np.generic):
                value = value.item()
            params[key] = value

        summary = (
            f"Best algorithm: {best['algorithm']}\n"
            f"Parameters: {params}\n"
            f"Silhouette: {best['silhouette']:.4f}\n"
            f"Calinski-Harabasz: {best['calinski_harabasz']:.4f}\n"
            f"Davies-Bouldin: {best['davies_bouldin']:.4f}\n"
        )
        summary_txt.write_text(summary)

    return metrics_df
