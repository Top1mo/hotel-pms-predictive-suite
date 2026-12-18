"""Compare every clustering model (baseline vs tuned) in one table.

Run after the model files (baseline and tuned): python -m src.clustering.compare_models
Reads every artifacts/<name>_summary.json (any team member's model) and writes
outputs/clustering/tables/clustering_comparison.csv.
"""
import json

import pandas as pd

from src.clustering.experiment import ARTIFACTS, MIN_STABILITY, N_SHUFFLES, TABLES

METRICS = ["silhouette_val", "davies_bouldin_val", "stability_ari", "shuffles_passed", "smallest_cluster", "fit_seconds"]


def comparison_table():
    rows = []
    for path in sorted(ARTIFACTS.glob("*_summary.json")):
        name = path.name[: -len("_summary.json")]
        summary = json.loads(path.read_text())
        title = summary.get("algorithm", name.replace("_", " ").title())
        tuned_keys = [k for k in summary.get("search_space", {}) if k != "n_clusters"]
        for config in ("baseline", "tuned"):
            r = summary.get(config)
            if not r:                 # e.g. tuned run before its baseline file was run
                continue
            rows.append({"model": title, "file": name, "config": config, "k": int(r["n_clusters"]),
                         "settings": ", ".join(f"{s}={r[s]}" for s in tuned_keys if s in r),
                         **{m: r.get(m) for m in METRICS}})
    return pd.DataFrame(rows)


def run():
    table = comparison_table()
    if table.empty:
        print("No *_summary.json in artifacts/: run the clustering model files first.")
        return table
    TABLES.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(TABLES / "clustering_comparison.csv", index=False)
    print(table.drop(columns="file").round(3).to_string(index=False))
    tuned = table[table["config"] == "tuned"]
    stable = tuned[(tuned["stability_ari"] >= MIN_STABILITY) & (tuned["shuffles_passed"] == N_SHUFFLES)]
    pool = stable if not stable.empty else tuned
    best = pool.sort_values(["silhouette_val", "davies_bouldin_val"], ascending=[False, True]).iloc[0]
    print(f"\nBest tuned model (must pass every shuffle, then validation silhouette): "
          f"{best['model']}, k={best['k']} ({best['settings']})")
    return table


if __name__ == "__main__":
    run()
