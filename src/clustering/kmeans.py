"""K-Means: baseline vs tuned. Run: python -m src.clustering.kmeans

Tuned K-Means. Hyperparameters searched (besides k):
- algorithm: "lloyd" (classic) or "elkan" (uses the triangle inequality to skip distance checks)
- max_iter:  how many update rounds are allowed
- tol:       how small a change counts as "converged" (larger = stops earlier)
These mainly change speed and convergence; comparing them shows whether they change the clusters.
"""
from sklearn.cluster import KMeans

from src.clustering.experiment import SEED, run_experiment

NAME = "kmeans"        # prefix of every output file

SEARCH_SPACE = {"n_clusters": list(range(2, 11)),    
                "algorithm": ["lloyd", "elkan"],
                "max_iter": [50, 300],
                "tol": [1e-4, 1e-2]}

# 9 * 2 * 2 * 2  = 72 combinations, but only 9 unique clusterings (same n_clusters and init).

# Baseline: sklearn defaults (n_clusters=8, lloyd, max_iter=300, tol=1e-4)
BASELINE = {"n_clusters": 8, "algorithm": "lloyd", "max_iter": 300, "tol": 1e-4}


def build(p):
    return KMeans(n_clusters=int(p["n_clusters"]), algorithm=p["algorithm"], max_iter=int(p["max_iter"]),
                  tol=float(p["tol"]), n_init=10, random_state=SEED)


def inertia(model, Zt):
    return {"inertia": model.inertia_, "iterations": int(model.n_iter_)}


def run():
    return run_experiment(NAME, "K-Means", SEARCH_SPACE, build, BASELINE,
                        extra=inertia, extra_panel=("inertia", "Elbow (inertia, lower better)"))


if __name__ == "__main__":
    run()
