"""Agglomerative (hierarchical) clustering BASELINE (sklearn defaults).
Run: python -m src.clustering.agglomerative_baseline

Builds a tree by repeatedly merging the closest groups. Two ways to make it fit this data size:
- sample: plain agglomerative clustering on a fixed random sample of SAMPLE_SIZE training
  bookings (full clustering on all rows is too slow and memory-heavy without a graph).
- graph:  ward on ALL training rows, but only neighbouring bookings may be merged
  (k-nearest-neighbour connectivity graph). Uses every row, so it depends less on which rows
  were sampled (more stable when refitted).
Other bookings (validation, new bookings in the app) are assigned to the cluster with the
nearest centre, so the model has a predict step.
The tuned version is agglomerative_tuned.py; it reuses build() from this file.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import NearestCentroid, kneighbors_graph

from src.clustering.experiment import SEED, dense, run_baseline

NAME = "agglomerative"   # prefix of every output file
SAMPLE_SIZE = 5000       # documented sample for hierarchical clustering

# Baseline: sklearn defaults (n_clusters=2, ward, euclidean), on the 5,000-row sample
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
        # Many bookings have identical features, so equally close rows are merged in whatever order
        # they arrive - the tree changed when the rows were shuffled. Sorting the rows into one fixed
        # order first makes the result independent of the row order (all rows are kept).
        order = np.lexsort(X.T[::-1])
        X = X[order]
        if self.n_neighbors:                # graph mode: every row, merge neighbours only
            graph = kneighbors_graph(X, self.n_neighbors, include_self=False)
            labels = AgglomerativeClustering(n_clusters=self.n_clusters, linkage=self.linkage,
                                             metric=self.metric, connectivity=graph).fit_predict(X)
            self.assigner_ = NearestCentroid().fit(X, labels)
            self.labels_ = np.empty_like(labels)
            self.labels_[order] = labels    # back to the caller's row order
            return self
        rng = np.random.default_rng(self.random_state)
        idx = rng.choice(len(X), size=min(self.sample_size, len(X)), replace=False)
        self.sample_ = X[idx]
        self.sample_labels_ = AgglomerativeClustering(
            n_clusters=self.n_clusters, linkage=self.linkage, metric=self.metric).fit_predict(self.sample_)
        self.assigner_ = NearestCentroid().fit(self.sample_, self.sample_labels_)
        self.labels_ = np.empty(len(X), dtype=int)
        self.labels_[order] = self.predict(X)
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


def run():
    return run_baseline(NAME, "Agglomerative", build, BASELINE)


if __name__ == "__main__":
    # Import run from the module path (not this __main__ copy), so the saved model stores
    # src.clustering.agglomerative_baseline.SampledAgglomerative and can be loaded by the app and
    # the notebook. Calling run() directly would save it under "__main__" (cannot be loaded elsewhere).
    from src.clustering.agglomerative_baseline import run as module_run
    module_run()
