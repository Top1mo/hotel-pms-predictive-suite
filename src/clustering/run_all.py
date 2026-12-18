"""Run the whole clustering analysis in the right order (baseline before tuned, then the comparison).

    python -m src.clustering.run_all                  # all three algorithms (Agglomerative takes a few minutes)
    python -m src.clustering.run_all kmeans gmm       # only some of them

Outputs: artifacts/<algo>_baseline.joblib, artifacts/<algo>.joblib (tuned), their JSON summaries,
and tables/figures under outputs/clustering/.
"""
import importlib
import sys
import time

ALGORITHMS = ("kmeans", "gmm", "agglomerative")


def steps(algorithms=ALGORITHMS):
    """Module names to run, in order: each baseline before its tuned file, the comparison last."""
    order = [f"{a}_{part}" for a in algorithms for part in ("baseline", "tuned")]
    return order + ["compare_models"]


def run(algorithms=ALGORITHMS):
    for name in steps(algorithms):
        start = time.time()
        print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
        importlib.import_module(f"src.clustering.{name}").run()
        print(f"[{name} done in {time.time() - start:.0f}s]")


if __name__ == "__main__":
    chosen = sys.argv[1:] or list(ALGORITHMS)
    unknown = [a for a in chosen if a not in ALGORITHMS]
    if unknown:
        sys.exit(f"Unknown algorithm(s): {unknown}. Choose from {list(ALGORITHMS)}")
    run(chosen)
