"""K-Means clustering: baseline vs tuned. Run: python -m src.clustering.kmeans"""
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.pipeline import Pipeline

from src.data.loader import CATEGORICAL_COLUMNS
from src.preprocessing.pipelines import make_preprocessor, task_data

ROOT = Path(__file__).resolve().parents[2]
TABLES, FIGURES, ARTIFACTS = (ROOT / "outputs" / "tables", ROOT / "outputs" / "figures", ROOT / "artifacts")
SEED = 42
SIL_SAMPLE = 10000          # silhouette is slow, use a sample

SEARCH_SPACE = {"n_clusters": list(range(2, 11)),
                "init": ["k-means++", "random"],
                "n_init": [10, 30]}

# Selection rule: valid settings, then best validation silhouette
MIN_CLUSTER_FRAC = 0.05     # no tiny clusters
MIN_STABILITY = 0.90        # same groups on validation
MIN_K = 3                   # k=2 is too coarse


def _dense(z):
    return z.toarray() if hasattr(z, "toarray") else np.asarray(z)


def load_splits():
    read = lambda n: pd.read_csv(ROOT / "data" / "splits" / f"{n}.csv", index_col="row_id",
                                 dtype={c: "string" for c in CATEGORICAL_COLUMNS})
    return read("train"), read("validation")


def score(model, Zt, Zv):
    """Unsupervised scores for one fitted model."""
    lt, lv = model.labels_, model.predict(Zv)
    refit = KMeans(n_clusters=model.n_clusters, init=model.init, n_init=model.n_init,
                   random_state=SEED).fit(Zv)
    return {
        "inertia": model.inertia_,
        "silhouette_train": silhouette_score(Zt, lt, sample_size=SIL_SAMPLE, random_state=SEED),
        "davies_bouldin_train": davies_bouldin_score(Zt, lt),
        "calinski_harabasz_train": calinski_harabasz_score(Zt, lt),
        "silhouette_val": silhouette_score(Zv, lv, sample_size=SIL_SAMPLE, random_state=SEED),
        "davies_bouldin_val": davies_bouldin_score(Zv, lv),
        "stability_ari": adjusted_rand_score(lv, refit.labels_),
        "smallest_cluster": np.bincount(lt, minlength=model.n_clusters).min() / len(lt),
    }


def run():
    train, val = load_splits()
    Xt, Xv = task_data(train, "clustering")[0], task_data(val, "clustering")[0]
    pre = make_preprocessor("clustering").fit(Xt)                 # fit on train only
    Zt, Zv = _dense(pre.transform(Xt)), _dense(pre.transform(Xv))
    print(f"train={Zt.shape}  validation={Zv.shape}")

    # Baseline: sklearn defaults
    t = time.time()
    base = KMeans(random_state=SEED).fit(Zt)
    baseline = {"config": "baseline", "n_clusters": base.n_clusters, "init": base.init,
                "n_init": base._n_init, **score(base, Zt, Zv), "fit_seconds": time.time() - t}

    # Grid search
    runs = []
    for k in SEARCH_SPACE["n_clusters"]:
        for init in SEARCH_SPACE["init"]:
            for n_init in SEARCH_SPACE["n_init"]:
                t = time.time()
                m = KMeans(n_clusters=k, init=init, n_init=n_init, random_state=SEED).fit(Zt)
                runs.append({"n_clusters": k, "init": init, "n_init": n_init,
                             **score(m, Zt, Zv), "fit_seconds": time.time() - t})
        print(f"k={k} done")
    runs = pd.DataFrame(runs)
    runs["passes_rule"] = ((runs["smallest_cluster"] >= MIN_CLUSTER_FRAC)
                           & (runs["stability_ari"] >= MIN_STABILITY)
                           & (runs["n_clusters"] >= MIN_K))
    runs.round(4).to_csv(TABLES / "kmeans_search.csv", index=False)

    best = (runs[runs["passes_rule"]]
            .sort_values(["silhouette_val", "davies_bouldin_val"], ascending=[False, True]).iloc[0])
    tuned = {"config": "tuned", **best.drop("passes_rule").to_dict()}

    table = pd.DataFrame([baseline, tuned])
    table.round(4).to_csv(TABLES / "kmeans_baseline_vs_tuned.csv", index=False)
    print("\n" + table.round(4).to_string(index=False))

    # Final pipeline, saved for the app
    final = Pipeline([("preprocess", make_preprocessor("clustering")),
                      ("model", KMeans(n_clusters=int(best["n_clusters"]), init=best["init"],
                                       n_init=int(best["n_init"]), random_state=SEED))]).fit(Xt)
    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump(final, ARTIFACTS / "kmeans_pipeline.joblib")

    # Cluster profiles (ADR / IsCanceled only used here, after clustering)
    both = pd.concat([train, val])
    labels = final.predict(task_data(both, "clustering")[0])
    nights = both["StaysInWeekendNights"] + both["StaysInWeekNights"]
    profile = both.assign(cluster=labels, nights=nights).groupby("cluster").agg(
        size=("LeadTime", "size"),
        lead_time=("LeadTime", "mean"),
        nights=("nights", "mean"),
        adults=("Adults", "mean"),
        children=("Children", "mean"),
        repeated_guest=("IsRepeatedGuest", "mean"),
        has_company=("Company", lambda s: s.notna().mean()),
        top_month=("ArrivalDateMonth", lambda s: s.mode().iat[0]),
        top_segment=("MarketSegment", lambda s: s.mode().iat[0]),
        top_room=("ReservedRoomType", lambda s: s.mode().iat[0]),
        adr_after=("ADR", "mean"),
        cancel_rate_after=("IsCanceled", "mean"),
    )
    profile.insert(1, "share", profile["size"] / profile["size"].sum())
    profile.round(2).to_csv(TABLES / "kmeans_profiles.csv")
    print("\nTuned cluster profiles:\n" + profile.round(2).to_string())

    # Figures
    best_per_k = runs.sort_values("silhouette_val", ascending=False).groupby("n_clusters").head(1).sort_values("n_clusters")
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    for a, col, title in zip(ax, ["inertia", "silhouette_val", "davies_bouldin_val", "stability_ari"],
                             ["Elbow (inertia, lower better)", "Silhouette on validation (higher better)",
                              "Davies-Bouldin on validation (lower better)", "Stability ARI (higher better)"]):
        a.plot(best_per_k["n_clusters"], best_per_k[col], marker="o")
        a.axvline(best["n_clusters"], color="red", ls="--", lw=1)
        a.set_title(title, fontsize=9); a.set_xlabel("k")
    ax[3].axhline(MIN_STABILITY, color="grey", ls=":", lw=1)
    fig.tight_layout(); fig.savefig(FIGURES / "kmeans_k_selection.png", dpi=150); plt.close(fig)

    Zall = _dense(final.named_steps["preprocess"].transform(task_data(both, "clustering")[0]))
    pca = PCA(n_components=2, random_state=SEED).fit(Zt)
    P = pca.transform(Zall)
    fig, a = plt.subplots(figsize=(6, 5))
    sc = a.scatter(P[:, 0], P[:, 1], c=labels, s=2, cmap="tab10", alpha=0.5)
    a.legend(*sc.legend_elements(), title="cluster", fontsize=7)
    a.set_xlabel("PC1"); a.set_ylabel("PC2")
    a.set_title(f"Tuned K-Means (k={int(best['n_clusters'])}) in PCA space "
                f"({pca.explained_variance_ratio_.sum():.0%} of variance)", fontsize=9)
    fig.tight_layout(); fig.savefig(FIGURES / "kmeans_pca.png", dpi=150); plt.close(fig)

    summary = {"search_space": SEARCH_SPACE,
               "selection_rule": {"min_cluster_frac": MIN_CLUSTER_FRAC, "min_stability_ari": MIN_STABILITY,
                                  "min_k": MIN_K, "then": "max validation silhouette, tie -> min validation Davies-Bouldin"},
               "baseline": {k: (v.item() if hasattr(v, "item") else v) for k, v in baseline.items()},
               "tuned": {k: (v.item() if hasattr(v, "item") else v) for k, v in tuned.items()},
               "seed": SEED}
    (ARTIFACTS / "kmeans_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nSaved {ARTIFACTS / 'kmeans_pipeline.joblib'} and tables/figures under outputs/")
    return table


if __name__ == "__main__":
    run()
