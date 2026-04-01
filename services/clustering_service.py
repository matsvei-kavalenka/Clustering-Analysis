from dataclasses import dataclass
from importlib import import_module
from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering, BisectingKMeans, DBSCAN, KMeans
from sklearn.metrics import pairwise_distances

from utils.metrics import evaluate_clustering

try:
    MiniSom = import_module("minisom").MiniSom
    MINISOM_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    MiniSom = None
    MINISOM_AVAILABLE = False


@dataclass
class ClusteringRun:
    algorithm: str
    params: dict[str, Any]
    metrics: dict[str, Any]


def _cost_to_medoids(X: np.ndarray, medoid_indices: np.ndarray) -> float:
    medoids = X[medoid_indices]
    distances = pairwise_distances(X, medoids, metric="euclidean")
    return float(np.min(distances, axis=1).sum())


def _assign_labels(X: np.ndarray, medoid_indices: np.ndarray) -> np.ndarray:
    medoids = X[medoid_indices]
    distances = pairwise_distances(X, medoids, metric="euclidean")
    return np.argmin(distances, axis=1)


def _initialize_medoids_kpp(X: np.ndarray, k: int, random_state: int) -> np.ndarray:
    rng = np.random.default_rng(random_state)
    n_samples = X.shape[0]

    first = int(rng.integers(0, n_samples))
    medoids = [first]

    while len(medoids) < k:
        distances = pairwise_distances(X, X[np.array(medoids)])
        min_sq = np.min(distances, axis=1) ** 2
        probs = min_sq / np.sum(min_sq)
        candidate = int(rng.choice(n_samples, p=probs))
        if candidate not in medoids:
            medoids.append(candidate)

    return np.array(medoids)


def _fit_kmedoids_approx(
    X: np.ndarray,
    k: int,
    random_state: int,
    num_local: int = 3,
    max_neighbor: int = 80,
) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(random_state)
    n_samples = X.shape[0]

    best_medoids: np.ndarray | None = None
    best_cost = np.inf

    for local_idx in range(num_local):
        medoids = _initialize_medoids_kpp(X, k=k, random_state=random_state + local_idx)
        current_cost = _cost_to_medoids(X, medoids)
        neighbors_checked = 0

        while neighbors_checked < max_neighbor:
            medoid_pos = int(rng.integers(0, k))
            non_medoids = np.setdiff1d(np.arange(n_samples), medoids)
            swap_candidate = int(rng.choice(non_medoids))

            candidate_medoids = medoids.copy()
            candidate_medoids[medoid_pos] = swap_candidate
            candidate_cost = _cost_to_medoids(X, candidate_medoids)

            if candidate_cost < current_cost:
                medoids = candidate_medoids
                current_cost = candidate_cost
                neighbors_checked = 0
            else:
                neighbors_checked += 1

        if current_cost < best_cost:
            best_cost = current_cost
            best_medoids = medoids

    if best_medoids is None:
        raise RuntimeError("KMedoids approximation failed")

    labels = _assign_labels(X, best_medoids)
    return best_medoids, labels, float(best_cost)


def _run_clarans_single(
    X: np.ndarray,
    k: int,
    random_state: int,
    num_local: int = 2,
    max_neighbor: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    n_samples = X.shape[0]

    best_medoids: np.ndarray | None = None
    best_cost = np.inf

    for _ in range(num_local):
        medoids = rng.choice(n_samples, size=k, replace=False)
        current_cost = _cost_to_medoids(X, medoids)
        neighbors_checked = 0

        while neighbors_checked < max_neighbor:
            medoid_pos = int(rng.integers(0, k))
            non_medoids = np.setdiff1d(np.arange(n_samples), medoids)
            swap_candidate = int(rng.choice(non_medoids))

            candidate_medoids = medoids.copy()
            candidate_medoids[medoid_pos] = swap_candidate
            candidate_cost = _cost_to_medoids(X, candidate_medoids)

            if candidate_cost < current_cost:
                medoids = candidate_medoids
                current_cost = candidate_cost
                neighbors_checked = 0
            else:
                neighbors_checked += 1

        if current_cost < best_cost:
            best_cost = current_cost
            best_medoids = medoids

    if best_medoids is None:
        raise RuntimeError("CLARANS failed to find medoids")

    return best_medoids, _assign_labels(X, best_medoids)


def run_kmeans(X: np.ndarray, k_values: list[int]) -> list[ClusteringRun]:
    results: list[ClusteringRun] = []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X)
        metrics = evaluate_clustering(X, labels, inertia=float(model.inertia_))
        results.append(ClusteringRun("kmeans", {"k": k}, metrics))
    return results


def run_pam(X: np.ndarray, k_values: list[int]) -> list[ClusteringRun]:
    results: list[ClusteringRun] = []
    for k in k_values:
        _, labels, inertia = _fit_kmedoids_approx(X, k=k, random_state=42, num_local=4, max_neighbor=120)
        metrics = evaluate_clustering(X, labels, inertia=inertia)
        results.append(ClusteringRun("pam", {"k": k}, metrics))
    return results


def run_clara(X: np.ndarray, k_values: list[int], sample_ratio: float = 0.2, n_trials: int = 5) -> list[ClusteringRun]:
    results: list[ClusteringRun] = []
    n_samples = X.shape[0]
    sample_size = max(50, int(n_samples * sample_ratio))
    sample_size = min(sample_size, n_samples)
    rng = np.random.default_rng(42)

    for k in k_values:
        best_labels: np.ndarray | None = None
        best_inertia = np.inf

        for _ in range(n_trials):
            sample_idx = rng.choice(n_samples, size=sample_size, replace=False)
            sample = X[sample_idx]

            sample_medoids, _, _ = _fit_kmedoids_approx(
                sample,
                k=k,
                random_state=42 + k,
                num_local=2,
                max_neighbor=70,
            )

            medoids = sample[sample_medoids]
            distances = pairwise_distances(X, medoids)
            labels = np.argmin(distances, axis=1)
            inertia = float(np.min(distances, axis=1).sum())

            if inertia < best_inertia:
                best_inertia = inertia
                best_labels = labels

        if best_labels is None:
            continue

        metrics = evaluate_clustering(X, best_labels, inertia=float(best_inertia))
        results.append(ClusteringRun("clara", {"k": k}, metrics))

    return results


def run_clarans(X: np.ndarray, k_values: list[int]) -> list[ClusteringRun]:
    results: list[ClusteringRun] = []
    for k in k_values:
        medoids, labels = _run_clarans_single(X, k=k, random_state=42 + k, num_local=3, max_neighbor=60)
        medoid_cost = _cost_to_medoids(X, medoids)
        metrics = evaluate_clustering(X, labels, inertia=medoid_cost)
        results.append(ClusteringRun("clarans", {"k": k}, metrics))
    return results


def run_hierarchical_agglomerative(X: np.ndarray, k_values: list[int]) -> list[ClusteringRun]:
    results: list[ClusteringRun] = []
    for k in k_values:
        model = AgglomerativeClustering(n_clusters=k, linkage="ward")
        labels = model.fit_predict(X)
        metrics = evaluate_clustering(X, labels)
        results.append(ClusteringRun("hierarchical_agglomerative", {"k": k}, metrics))
    return results


def run_hierarchical_divisive(X: np.ndarray, k_values: list[int]) -> list[ClusteringRun]:
    results: list[ClusteringRun] = []
    for k in k_values:
        model = BisectingKMeans(n_clusters=k, random_state=42)
        labels = model.fit_predict(X)
        metrics = evaluate_clustering(X, labels, inertia=float(model.inertia_))
        results.append(ClusteringRun("hierarchical_divisive", {"k": k}, metrics))
    return results


def run_dbscan(X: np.ndarray, eps_values: list[float], min_samples_values: list[int]) -> list[ClusteringRun]:
    results: list[ClusteringRun] = []
    for eps in eps_values:
        for min_samples in min_samples_values:
            model = DBSCAN(eps=eps, min_samples=min_samples)
            labels = model.fit_predict(X)
            metrics = evaluate_clustering(X, labels)
            results.append(ClusteringRun("dbscan", {"eps": eps, "min_samples": min_samples}, metrics))
    return results


def run_som(X: np.ndarray, k_values: list[int]) -> list[ClusteringRun]:
    results: list[ClusteringRun] = []
    if not MINISOM_AVAILABLE:
        return results

    for k in k_values:
        rows = int(np.floor(np.sqrt(k)))
        cols = int(np.ceil(k / max(rows, 1)))
        rows = max(rows, 1)
        cols = max(cols, 1)

        som = MiniSom(x=rows, y=cols, input_len=X.shape[1], sigma=1.0, learning_rate=0.5, random_seed=42)
        som.random_weights_init(X)
        som.train_random(X, 1000)

        winner_pairs = np.array([som.winner(x) for x in X])
        labels = winner_pairs[:, 0] * cols + winner_pairs[:, 1]
        _, compact_labels = np.unique(labels, return_inverse=True)

        metrics = evaluate_clustering(X, compact_labels)
        results.append(ClusteringRun("som", {"k": k, "grid": f"{rows}x{cols}"}, metrics))

    return results
