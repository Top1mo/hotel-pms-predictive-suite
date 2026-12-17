"""K-Means TUNED (grid search). Run after the baseline: python -m src.clustering.kmeans_tuned

Hyperparameters searched (besides k):
- algorithm: "lloyd" (classic) or "elkan" (uses the triangle inequality to skip distance checks)
- max_iter:  how many update rounds are allowed
- tol:       how small a change counts as "converged" (larger = stops earlier)
9 * 2 * 2 * 2 = 72 settings; algorithm/max_iter/tol mostly change speed, so choosing k matters most.
The best setting (selection rule in experiment.py) is saved as artifacts/kmeans.joblib - the model the app uses.
"""
from src.clustering.experiment import run_tuned
from src.clustering.kmeans_baseline import NAME, build, inertia

SEARCH_SPACE = {"n_clusters": list(range(2, 11)),
                "algorithm": ["lloyd", "elkan"],
                "max_iter": [50, 300],
                "tol": [1e-4, 1e-2]}


def run():
    return run_tuned(NAME, "K-Means", SEARCH_SPACE, build,
                     extra=inertia, extra_panel=("inertia", "Elbow (inertia, lower better)"))


if __name__ == "__main__":
    run()
