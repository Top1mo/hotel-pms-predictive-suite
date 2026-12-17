"""Agglomerative (hierarchical) clustering: baseline vs tuned.
Run: python -m src.clustering.agglomerative

Builds a tree by repeatedly merging the closest groups. Two ways to make it fit this data size:
- sample: plain agglomerative clustering on a fixed random sample of SAMPLE_SIZE training
  bookings (full clustering on all rows is too slow and memory-heavy without a graph).
- graph:  ward on ALL training rows, but only neighbouring bookings may be merged
  (k-nearest-neighbour connectivity graph). Uses every row, so it depends less on which rows
  were sampled (more stable when refitted).
Other bookings (validation, new bookings in the app) are assigned to the cluster with the
nearest centre, so the model has a predict step.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import NearestCentroid, kneighbors_graph

from src.clustering.experiment import FIGURES, SEED, dense, run_experiment

NAME = "agglomerative"   # prefix of every output file
SAMPLE_SIZE = 5000          # documented sample for hierarchical clustering
DENDROGRAM_SAMPLE = 1000

# ward only works with euclidean distance; the other linkages are tried with 3 distances
LINKAGE_METRIC = [("ward", "euclidean"),
                  ("average", "euclidean"), ("average", "manhattan"), ("average", "cosine"),
                  ("complete", "euclidean"), ("complete", "manhattan"), ("complete", "cosine")]
# "+graphN": ward on all rows, merging only each booking's N nearest neighbours
GRAPH_NEIGHBOURS = [5, 10, 20]
SEARCH_SPACE = {"n_clusters": list(range(2, 11)),
                "linkage_metric": [f"{l}/{m}" for l, m in LINKAGE_METRIC]
                                  + [f"ward/euclidean+graph{n}" for n in GRAPH_NEIGHBOURS]}

# Baseline: sklearn defaults (n_clusters=2, ward, euclidean)
BASELINE = {"n_clusters": 2, "linkage_metric": "ward/euclidean"}


class SampledAgglomerative(ClusterMixin, BaseEstimator):
    """Agglomerative clustering on a sample, nearest-centre assignment for everything else."""

    def __init__(self, n_clusters=2, linkage="ward", metric="euclidean", sample_size=SAMPLE_SIZE,
                 random_state=SEED, n_neighbors=None):
        self.n_clusters = n_clusters
        self.linkage = linkage
        self.metric = metric
        self.sample_size = sample_size
        self.random_state = random_state
        self.n_neighbors = n_neighbors      # None = sample mode, a number = graph mode on all rows

    def fit(self, X, y=None):
        X = dense(X)
        if self.n_neighbors:                # graph mode: every row, merge neighbours only
            graph = kneighbors_graph(X, self.n_neighbors, include_self=False)
            labels = AgglomerativeClustering(n_clusters=self.n_clusters, linkage=self.linkage,
                                             metric=self.metric, connectivity=graph).fit_predict(X)
            self.assigner_ = NearestCentroid().fit(X, labels)
            self.labels_ = labels
            return self
        rng = np.random.default_rng(self.random_state)
        idx = rng.choice(len(X), size=min(self.sample_size, len(X)), replace=False)
        self.sample_ = X[idx]
        self.sample_labels_ = AgglomerativeClustering(
            n_clusters=self.n_clusters, linkage=self.linkage, metric=self.metric).fit_predict(self.sample_)
        self.assigner_ = NearestCentroid().fit(self.sample_, self.sample_labels_)
        self.labels_ = self.predict(X)
        return self

    def predict(self, X):
        return self.assigner_.predict(dense(X)).astype(int)


def parse(linkage_metric):
    """'complete/cosine' -> ('complete', 'cosine', None); 'ward/euclidean+graph10' -> ('ward', 'euclidean', 10)"""
    link, rest = linkage_metric.split("/")
    metric, _, graph = rest.partition("+graph")
    return link, metric, int(graph) if graph else None


def build(p):
    link, metric, neighbours = parse(p["linkage_metric"])
    return SampledAgglomerative(n_clusters=int(p["n_clusters"]), linkage=link, metric=metric,
                                n_neighbors=neighbours)


def plot_dendrogram(final, Zt, best_params):
    """Dendrogram of the tuned linkage on a 1,000-row random sample of the training data."""
    link, metric, _ = parse(best_params["linkage_metric"])
    rng = np.random.default_rng(SEED)
    sample = Zt[rng.choice(len(Zt), size=DENDROGRAM_SAMPLE, replace=False)]
    scipy_metric = {"manhattan": "cityblock"}.get(metric, metric)
    tree = linkage(sample, method=link, metric=scipy_metric)
    fig = plt.figure(figsize=(10, 4))
    dendrogram(tree, truncate_mode="lastp", p=30, no_labels=False)
    plt.title(f"Dendrogram ({link} linkage, {metric} distance, {DENDROGRAM_SAMPLE:,}-row random training sample)",
              fontsize=9)
    plt.xlabel("merged groups (size in brackets)"); plt.ylabel("distance")
    fig.tight_layout(); fig.savefig(FIGURES / f"{NAME}_dendrogram.png", dpi=150); plt.close(fig)


def run():
    return run_experiment(NAME, "Agglomerative", SEARCH_SPACE, build, BASELINE,
                          extra_panel=("calinski_harabasz_train", "Calinski-Harabasz on train (higher better)"),
                          after_fit=plot_dendrogram)


if __name__ == "__main__":
    # Import run from the module path (not this __main__ copy), so the saved model stores
    # src.clustering.agglomerative.SampledAgglomerative and can be loaded by
    # the app, the notebook and compare_models.py. Calling run() directly saved it under "__main__".
    from src.clustering.agglomerative import run as module_run
    module_run()
