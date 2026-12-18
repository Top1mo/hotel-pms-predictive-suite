"""Agglomerative clustering TUNED (grid search). Run after the baseline:
python -m src.clustering.agglomerative_tuned

Hyperparameters searched (besides k):
- linkage/metric: how the distance between two groups is measured (ward, average, complete) and
  which distance is used (euclidean, manhattan, cosine) - on the 5,000-row sample
- "+graphN":      ward on ALL rows, merging only each booking's N nearest neighbours
The best setting is saved as artifacts/agglomerative.joblib, plus a dendrogram figure.

Row order: many bookings have identical features, so the order of the rows used to decide which of them
merge first, and the shuffle check (experiment.py) failed. SampledAgglomerative.fit now sorts the rows into
one fixed order before building the tree, so the result no longer depends on how the rows arrive.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage

from src.clustering.agglomerative_baseline import NAME, build, parse
from src.clustering.experiment import FIGURES, SEED, run_tuned

DENDROGRAM_SAMPLE = 1000

# ward only works with euclidean distance; the other linkages are tried with 3 distances
LINKAGE_METRIC = [("ward", "euclidean"),
                  ("average", "euclidean"), ("average", "manhattan"), ("average", "cosine"),
                  ("complete", "euclidean"), ("complete", "manhattan"), ("complete", "cosine")]
GRAPH_NEIGHBOURS = [5, 10, 20]
SEARCH_SPACE = {"n_clusters": list(range(2, 11)),
                "linkage_metric": [f"{l}/{m}" for l, m in LINKAGE_METRIC]
                                  + [f"ward/euclidean+graph{n}" for n in GRAPH_NEIGHBOURS]}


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
    return run_tuned(NAME, "Agglomerative", SEARCH_SPACE, build,
                     extra_panel=("calinski_harabasz_train", "Calinski-Harabasz on train (higher better)"),
                     after_fit=plot_dendrogram)


if __name__ == "__main__":
    # see agglomerative_baseline.py: import run from the module path so the saved model can be loaded
    from src.clustering.agglomerative_tuned import run as module_run
    module_run()
