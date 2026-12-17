"""Gaussian Mixture TUNED (grid search). Run after the baseline: python -m src.clustering.gmm_tuned

Hyperparameters searched (besides k):
- covariance_type: how flexible each cluster's shape is (full > tied > diag > spherical)
- init_params:     how the starting centres are chosen
BIC (lower better) is also reported. The best setting is saved as artifacts/gmm.joblib.
"""
from src.clustering.experiment import run_tuned
from src.clustering.gmm_baseline import NAME, build, information_criteria

SEARCH_SPACE = {"n_clusters": list(range(2, 11)),
                "covariance_type": ["full", "tied", "diag", "spherical"],
                "init_params": ["kmeans", "k-means++"],
                "n_init": [10]}      # with 1 start the result changed when the rows were shuffled


def run():
    return run_tuned(NAME, "Gaussian Mixture", SEARCH_SPACE, build,
                     extra=information_criteria, extra_panel=("bic", "BIC on train (lower better)"))


if __name__ == "__main__":
    run()
