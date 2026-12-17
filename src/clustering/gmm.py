"""Gaussian Mixture Model: baseline vs tuned. Run: python -m src.clustering.gmm

Soft clustering: each cluster is a Gaussian with its own shape. covariance_type sets how
flexible the shapes are (full > tied > diag > spherical). BIC (lower better) is also reported.
"""
from sklearn.mixture import GaussianMixture

from src.clustering.experiment import SEED, run_experiment

NAME = "gmm"           # prefix of every output file

SEARCH_SPACE = {"n_clusters": list(range(2, 11)),
                "covariance_type": ["full", "tied", "diag", "spherical"],
                "init_params": ["kmeans", "k-means++"]}

# Baseline: sklearn defaults, except n_components (default 1 is not a clustering) = 8 like K-Means
BASELINE = {"n_clusters": 8, "covariance_type": "full", "init_params": "kmeans"}


def build(p):
    return GaussianMixture(n_components=int(p["n_clusters"]), covariance_type=p["covariance_type"],
                           init_params=p["init_params"], reg_covar=1e-4, random_state=SEED)


def information_criteria(model, Zt):
    return {"bic": model.bic(Zt), "aic": model.aic(Zt), "converged": bool(model.converged_)}


def run():
    return run_experiment(NAME, "Gaussian Mixture", SEARCH_SPACE, build, BASELINE,
                          extra=information_criteria, extra_panel=("bic", "BIC on train (lower better)"))


if __name__ == "__main__":
    run()
