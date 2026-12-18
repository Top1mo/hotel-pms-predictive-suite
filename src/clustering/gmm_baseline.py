"""Gaussian Mixture BASELINE (sklearn defaults). Run: python -m src.clustering.gmm_baseline

Soft clustering: each cluster is a Gaussian with its own shape. The tuned version is gmm_tuned.py;
it reuses build() from this file, so both use the same model code.
"""
from sklearn.mixture import GaussianMixture

from src.clustering.experiment import SEED, run_baseline

NAME = "gmm"           # prefix of every output file

# Baseline: sklearn defaults, except n_components (default 1 is not a clustering) = 8 like K-Means,
# and reg_covar = 1e-4 (sklearn's 1e-6 can fail on the many 0/1 columns)
BASELINE = {"n_clusters": 8, "covariance_type": "full", "init_params": "kmeans", "n_init": 1, "reg_covar": 1e-4}


def build(p):
    return GaussianMixture(n_components=int(p["n_clusters"]), covariance_type=p["covariance_type"],
                           init_params=p["init_params"], n_init=int(p["n_init"]), reg_covar=float(p["reg_covar"]), random_state=SEED)


def information_criteria(model, Zt):
    return {"bic": model.bic(Zt), "aic": model.aic(Zt), "converged": bool(model.converged_)}


def run():
    return run_baseline(NAME, "Gaussian Mixture", build, BASELINE, extra=information_criteria)


if __name__ == "__main__":
    run()
