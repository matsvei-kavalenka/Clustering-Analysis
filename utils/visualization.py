from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_metric_by_k(metrics_df: pd.DataFrame, metric: str, out_file: str | Path) -> None:
    """Plot metric curves across k for each algorithm."""
    metric_df = metrics_df.dropna(subset=["k", metric]).copy()
    if metric_df.empty:
        return

    plt.figure(figsize=(10, 6))
    for algorithm, subset in metric_df.groupby("algorithm"):
        subset = subset.sort_values("k")
        plt.plot(subset["k"], subset[metric], marker="o", label=algorithm)

    plt.xlabel("k")
    plt.ylabel(metric)
    plt.title(f"{metric} by k")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(Path(out_file), dpi=150)
    plt.close()


def plot_algorithm_comparison(metrics_df: pd.DataFrame, metric: str, out_file: str | Path) -> None:
    """Plot the best score per algorithm for a selected metric."""
    filtered = metrics_df.dropna(subset=[metric]).copy()
    if filtered.empty:
        return

    best = filtered.sort_values(metric, ascending=False).drop_duplicates(subset=["algorithm"])
    best = best.sort_values(metric, ascending=False)

    plt.figure(figsize=(10, 6))
    plt.bar(best["algorithm"], best[metric])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel(metric)
    plt.title(f"Best {metric} score by algorithm")
    plt.tight_layout()
    plt.savefig(Path(out_file), dpi=150)
    plt.close()


def plot_benchmark_heatmap(metrics_df: pd.DataFrame, out_file: str | Path) -> None:
    """Heatmap of best metric value per algorithm (higher-is-better normalized)."""
    score_cols = ["silhouette", "calinski_harabasz", "davies_bouldin", "inertia"]
    available = [c for c in score_cols if c in metrics_df.columns]
    filtered = metrics_df.dropna(subset=["silhouette"]).copy()
    if filtered.empty:
        return

    best_rows: list[dict[str, object]] = []
    for algo, group in filtered.groupby("algorithm"):
        best_idx = group["silhouette"].idxmax()
        row: dict[str, object] = {"algorithm": algo}
        for col in available:
            row[col] = group.loc[best_idx, col]
        best_rows.append(row)

    best_df = pd.DataFrame(best_rows).set_index("algorithm")[available]

    # Normalize: silhouette & calinski_harabasz higher is better,
    # davies_bouldin & inertia lower is better (invert).
    normed = best_df.copy()
    for col in normed.columns:
        col_vals = normed[col].dropna()
        if col_vals.empty:
            continue
        mn, mx = col_vals.min(), col_vals.max()
        if mx == mn:
            normed[col] = 0.5
        else:
            normed[col] = (col_vals - mn) / (mx - mn)
        if col in ("davies_bouldin", "inertia"):
            normed[col] = 1 - normed[col]

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))

    # Raw scores table
    ax0 = axes[0]
    ax0.set_title("Best Scores by Algorithm (raw values)", fontsize=12, fontweight="bold")
    cell_text = []
    for _, row in best_df.iterrows():
        cell_text.append([f"{v:.4f}" if pd.notna(v) else "N/A" for v in row])
    table = ax0.table(
        cellText=cell_text,
        rowLabels=best_df.index.tolist(),
        colLabels=[c.replace("_", " ").title() for c in best_df.columns],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.6)
    ax0.axis("off")

    # Normalized heatmap
    ax1 = axes[1]
    data = normed.to_numpy(dtype=float)
    im = ax1.imshow(data, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
    ax1.set_xticks(range(len(normed.columns)))
    ax1.set_xticklabels([c.replace("_", " ").title() for c in normed.columns], rotation=30, ha="right")
    ax1.set_yticks(range(len(normed.index)))
    ax1.set_yticklabels(normed.index)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if not np.isnan(val):
                ax1.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=9,
                         color="black" if 0.3 < val < 0.7 else "white")
    ax1.set_title("Normalized Benchmark (1 = best)", fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax1, shrink=0.8)

    plt.tight_layout()
    plt.savefig(Path(out_file), dpi=150)
    plt.close()


def plot_optimal_k_chart(metrics_df: pd.DataFrame, out_file: str | Path) -> None:
    """For each algorithm, mark the optimal K on silhouette and Davies-Bouldin curves."""
    k_df = metrics_df.dropna(subset=["k", "silhouette"]).copy()
    if k_df.empty:
        return

    algorithms = sorted(k_df["algorithm"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for metric_name, ax, ascending in [("silhouette", axes[0], False), ("davies_bouldin", axes[1], True)]:
        for algo in algorithms:
            sub = k_df[k_df["algorithm"] == algo].sort_values("k")
            if sub.empty or sub[metric_name].isna().all():
                continue
            ax.plot(sub["k"], sub[metric_name], marker="o", label=algo, alpha=0.7)
            if ascending:
                best_idx = sub[metric_name].idxmin()
            else:
                best_idx = sub[metric_name].idxmax()
            best_k = sub.loc[best_idx, "k"]
            best_val = sub.loc[best_idx, metric_name]
            ax.annotate(
                f"k={int(best_k)}",
                xy=(best_k, best_val),
                xytext=(5, 10),
                textcoords="offset points",
                fontsize=8,
                fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": "red", "lw": 0.8},
            )
        ax.set_xlabel("k")
        ax.set_ylabel(metric_name.replace("_", " ").title())
        ax.set_title(f"Optimal K by {metric_name.replace('_', ' ').title()}")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(Path(out_file), dpi=150)
    plt.close()
