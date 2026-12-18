"""K-Means TUNED (grid search). Run after the baseline: python -m src.clustering.kmeans_tuned

Hyperparameters searched (besides k):
- init:   how the starting centres are chosen
- n_init: how many different starts are tried (the best one is kept)
9 * 2 * 2 = 36 settings, all tried. algorithm/max_iter/tol are not searched: they change speed, not the clusters.
The best setting (selection rule in experiment.py) is saved as artifacts/kmeans.joblib - the model the app uses.
"""
from src.clustering.experiment import run_tuned
from src.clustering.kmeans_baseline import NAME, build, inertia

SEARCH_SPACE = {"n_clusters": list(range(2, 11)),
                "init": ["k-means++", "random"],
                "n_init": [10, 30]}


def run():
    return run_tuned(NAME, "K-Means", SEARCH_SPACE, build,
                     extra=inertia, extra_panel=("inertia", "Elbow (inertia, lower better)"))


if __name__ == "__main__":
    run()
