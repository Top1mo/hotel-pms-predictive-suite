"""K-Means BASELINE (sklearn defaults). Run: python -m src.clustering.kmeans_baseline

The tuned version is kmeans_tuned.py; it reuses build() from this file, so both use the same model code.
"""
from sklearn.cluster import KMeans

from src.clustering.experiment import SEED, run_baseline

NAME = "kmeans"        # prefix of every output file

# Baseline: sklearn defaults (n_clusters=8, lloyd, max_iter=300, tol=1e-4)
BASELINE = {"n_clusters": 8, "algorithm": "lloyd", "max_iter": 300, "tol": 1e-4}


def build(p):
    return KMeans(n_clusters=int(p["n_clusters"]), algorithm=p["algorithm"], max_iter=int(p["max_iter"]),
                  tol=float(p["tol"]), n_init=10, random_state=SEED)


def inertia(model, Zt):
    return {"inertia": model.inertia_, "iterations": int(model.n_iter_)}


def run():
    return run_baseline(NAME, "K-Means", build, BASELINE, extra=inertia)


if __name__ == "__main__":
    run()
