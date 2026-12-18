"""Shared clustering experiment: one protocol, reused by every algorithm file.

Each algorithm has two files that both call this engine:
  <algo>_baseline.py -> run_baseline(): sklearn defaults, one model
  <algo>_tuned.py    -> run_tuned():    grid search + selection rule (reuses the baseline file's build())
Both use the same data, split, preprocessing and scores, so baseline vs tuned is a fair comparison.

Protocol (identical for every model so results are comparable):
- preprocessing fitted on the TRAIN split only; models fitted on train, scored on VALIDATION
- baseline = sklearn defaults; tuned = grid search over the algorithm's SEARCH_SPACE
- selection rule: smallest cluster >= 5%, stability ARI >= 0.90, k >= 3,
  then best validation silhouette (tie -> lowest validation Davies-Bouldin)
- shuffle check: the winner must also keep stability >= 0.90 in all 10 random row orders. One lucky
  row order is not enough; if the best setting fails, the next best one is checked
- no target is used to choose anything; ADR / IsCanceled only describe clusters afterwards
- the test split is never read
"""
import itertools
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.data.loader import CATEGORICAL_COLUMNS
from src.preprocessing.pipelines import make_preprocessor, task_data

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs" / "clustering"          # all clustering results in one place
TABLES, FIGURES, ARTIFACTS = (OUTPUTS / "tables", OUTPUTS / "figures", ROOT / "artifacts" / "clustering")
SEED = 42
SIL_SAMPLE = 10000          # silhouette is slow, use a sample

# Same selection rule for every model
MIN_CLUSTER_FRAC = 0.05     # no tiny clusters
MIN_STABILITY = 0.90        # same groups when refitted on validation
N_SHUFFLES = 10             # row orders tried by the shuffle check
MIN_K = 3                 # k=2 is too coarse


def dense(z):
    return z.toarray() if hasattr(z, "toarray") else np.asarray(z)


def load_splits():
    read = lambda n: pd.read_csv(ROOT / "data" / "splits" / f"{n}.csv", index_col="row_id",
                                 dtype={c: "string" for c in CATEGORICAL_COLUMNS})
    return read("train"), read("validation")


def scores(model, Zt, Zv, refit_labels_val):
    """Unsupervised scores for one fitted model (must have predict)."""
    lt, lv = model.predict(Zt), model.predict(Zv)
    k = int(lt.max()) + 1
    if len(np.unique(lt)) < 2 or len(np.unique(lv)) < 2:
        # everything fell into one cluster (e.g. GMM with a large reg_covar): no separation to score,
        # and n_found < n_clusters makes the setting fail the selection rule
        nan = float("nan")
        return {"silhouette_train": nan, "davies_bouldin_train": nan, "calinski_harabasz_train": nan,
                "silhouette_val": nan, "davies_bouldin_val": nan,
                "stability_ari": adjusted_rand_score(lv, refit_labels_val),
                "smallest_cluster": np.bincount(lt, minlength=k).min() / len(lt), "n_found": len(np.unique(lt))}
    return {
        "silhouette_train": silhouette_score(Zt, lt, sample_size=SIL_SAMPLE, random_state=SEED),
        "davies_bouldin_train": davies_bouldin_score(Zt, lt),
        "calinski_harabasz_train": calinski_harabasz_score(Zt, lt),
        "silhouette_val": silhouette_score(Zv, lv, sample_size=SIL_SAMPLE, random_state=SEED),
        "davies_bouldin_val": davies_bouldin_score(Zv, lv),
        "stability_ari": adjusted_rand_score(lv, refit_labels_val),
        "smallest_cluster": np.bincount(lt, minlength=k).min() / len(lt),
        "n_found": len(np.unique(lt)),
    }


def evaluate(build, params, Zt, Zv, extra=None):
    """Fit on train, score on validation, refit on validation for stability."""
    t = time.time()
    model = build(params).fit(Zt)
    fit_seconds = time.time() - t
    refit_val = build(params).fit(Zv).predict(Zv)
    row = {**params, **scores(model, Zt, Zv, refit_val), "fit_seconds": fit_seconds}
    if extra:
        row.update(extra(model, Zt))
    return row


def passes_rule(runs):
    return ((runs["smallest_cluster"] >= MIN_CLUSTER_FRAC) & (runs["stability_ari"] >= MIN_STABILITY)
            & (runs["n_clusters"] >= MIN_K) & (runs["n_found"] == runs["n_clusters"]))


def shuffle_check(build, params, Zt, Zv):
    """In how many of N_SHUFFLES random row orders does the setting keep stability >= MIN_STABILITY?"""
    passed = 0
    for seed in range(1, N_SHUFFLES + 1):
        train_rows = np.random.default_rng(seed).permutation(len(Zt))
        val_rows = np.random.default_rng(seed).permutation(len(Zv))
        labels = build(params).fit(Zt[train_rows]).predict(Zv)
        refit = build(params).fit(Zv[val_rows]).predict(Zv)
        passed += adjusted_rand_score(labels, refit) >= MIN_STABILITY
    return int(passed)


def select_best(runs, check):
    """check(row) -> number of shuffles passed. Returns the winning row, a note and the checks made."""
    by_score = lambda r: r.sort_values(["silhouette_val", "davies_bouldin_val"], ascending=[False, True])
    candidates = by_score(runs[runs["passes_rule"]])
    if candidates.empty:   # fall back: drop only the stability condition, and say so
        candidates = by_score(runs[(runs["smallest_cluster"] >= MIN_CLUSTER_FRAC) & (runs["n_clusters"] >= MIN_K)])
        best = candidates.iloc[0]
        return best, "no setting reached stability >= 0.90; best among settings meeting size and k rules", {best.name: check(best)}
    checks = {}
    for i, row in candidates.iterrows():
        checks[i] = check(row)
        print(f"  shuffle check: k={int(row['n_clusters'])}, silhouette {row['silhouette_val']:.4f} -> "
              f"{checks[i]}/{N_SHUFFLES} passed", flush=True)
        if checks[i] == N_SHUFFLES:
            return row, "selection rule and shuffle check met", checks
    return candidates.iloc[0], "selection rule met, but NO setting passed the shuffle check: not reliable", checks


def cluster_profiles(both, labels):
    """ADR / IsCanceled only used here, after clustering."""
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
    return profile


def cancellation_test(both, labels):
    """Chi-square test: does the cancellation rate depend on the cluster? (used only after clustering)"""
    table = pd.crosstab(labels, both["IsCanceled"].to_numpy())
    chi2, p, dof, _ = chi2_contingency(table)
    rates = pd.Series(both["IsCanceled"].to_numpy()).groupby(labels).mean()
    return {"chi2": float(chi2), "dof": int(dof), "chi2_p_value": float(p), "significant": bool(p < 0.05),
            "cancel_rate_per_cluster": {str(k): round(float(v), 4) for k, v in rates.items()}}


def _plain(d):
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in d.items()}


def prepare(make_pre=None):
    """Load train/validation, fit the preprocessing on TRAIN only, return everything the runs need."""
    make_pre = make_pre or (lambda: make_preprocessor("clustering"))
    train, val = load_splits()
    Xt, Xv = task_data(train, "clustering")[0], task_data(val, "clustering")[0]
    pre = make_pre().fit(Xt)                                      # fit on train only
    Zt, Zv = dense(pre.transform(Xt)), dense(pre.transform(Xv))
    return train, val, Xt, Zt, Zv, make_pre


def final_pipeline(make_pre, model):
    return Pipeline([("preprocess", make_pre()),
                     ("dense", FunctionTransformer(dense)),        # GMM needs a normal (dense) table
                     ("model", model)])


def run_baseline(name, title, build, baseline_params, extra=None, make_pre=None):
    """BASELINE: one model with sklearn's default settings. Saves artifacts/<name>_baseline.joblib
    and artifacts/<name>_baseline.json (its scores, read later by the tuned run for the comparison)."""
    train, val, Xt, Zt, Zv, make_pre = prepare(make_pre)
    print(f"{title} - baseline: train={Zt.shape}  validation={Zv.shape}")
    baseline = {"config": "baseline", **evaluate(build, baseline_params, Zt, Zv, extra)}
    print("\n" + pd.DataFrame([baseline]).round(4).to_string(index=False))

    final = final_pipeline(make_pre, build(baseline_params)).fit(Xt)
    ARTIFACTS.mkdir(exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, ARTIFACTS / f"{name}_baseline.joblib")
    both = pd.concat([train, val])
    profile = cluster_profiles(both, final.predict(task_data(both, "clustering")[0]))
    profile.round(2).to_csv(TABLES / f"{name}_baseline_profiles.csv")
    print("\nBaseline cluster profiles:\n" + profile.round(2).to_string())
    (ARTIFACTS / f"{name}_baseline.json").write_text(
        json.dumps({"algorithm": title, "params": baseline_params, "baseline": _plain(baseline), "seed": SEED},
                   indent=2, default=str))
    print(f"\nSaved {ARTIFACTS / (name + '_baseline.joblib')}. Now run the tuned file for the comparison.")
    return baseline


def run_tuned(name, title, search_space, build, extra=None, extra_panel=None, after_fit=None, make_pre=None):
    """TUNED: grid search over search_space, pick the best with the selection rule, save every output.
    If the baseline was run first, its scores are added to the baseline-vs-tuned table."""
    train, val, Xt, Zt, Zv, make_pre = prepare(make_pre)
    print(f"{title} - tuning: train={Zt.shape}  validation={Zv.shape}")
    baseline_file = ARTIFACTS / f"{name}_baseline.json"
    baseline = json.loads(baseline_file.read_text())["baseline"] if baseline_file.exists() else None
    if baseline is None:
        print(f"  (no {baseline_file.name} yet: run the baseline file first to get the comparison table)")

    runs = []
    keys = list(search_space)
    for values in itertools.product(*search_space.values()):
        runs.append(evaluate(build, dict(zip(keys, values)), Zt, Zv, extra))
        if len(runs) % 10 == 0:
            print(f"  {len(runs)} settings done")
    runs = pd.DataFrame(runs)
    runs["passes_rule"] = passes_rule(runs)
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    runs.round(4).to_csv(TABLES / f"{name}_search.csv", index=False)
    return finish(name, title, search_space, build, baseline, runs, train, val, Xt, Zt, Zv,
                  extra_panel, after_fit, make_pre)


def finish(name, title, search_space, build, baseline, runs, train, val, Xt, Zt, Zv,
           extra_panel=None, after_fit=None, make_pre=None):
    """Pick the tuned setting, save the final pipeline, profiles, figures and summary."""
    keys = list(search_space)
    plain = lambda row: {k: (row[k].item() if hasattr(row[k], "item") else row[k]) for k in keys}
    best, note, checks = select_best(runs, lambda row: shuffle_check(build, plain(row), Zt, Zv))
    tuned = {"config": "tuned", **best.drop("passes_rule").to_dict(), "shuffles_passed": checks[best.name]}
    table = pd.DataFrame([baseline, tuned] if baseline else [tuned])
    table.round(4).to_csv(TABLES / f"{name}_baseline_vs_tuned.csv", index=False)
    print("\n" + table.round(4).to_string(index=False))
    print(f"selection: {note}")

    # Final pipeline, saved for the app
    best_params = plain(best)
    make_pre = make_pre or (lambda: make_preprocessor("clustering"))
    final = final_pipeline(make_pre, build(best_params)).fit(Xt)
    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump(final, ARTIFACTS / f"{name}.joblib")

    both = pd.concat([train, val])
    labels = final.predict(task_data(both, "clustering")[0])
    profile = cluster_profiles(both, labels)
    profile.round(2).to_csv(TABLES / f"{name}_profiles.csv")
    print("\nTuned cluster profiles:\n" + profile.round(2).to_string())
    cancel_test = cancellation_test(both, labels)
    print(f"\nDoes cancellation differ between clusters? chi-square p-value = {cancel_test['chi2_p_value']:.2e} "
          f"({'yes' if cancel_test['significant'] else 'no evidence'})")

    # k-selection figure: best setting per k
    best_per_k = (runs.sort_values("silhouette_val", ascending=False)
                  .groupby("n_clusters").head(1).sort_values("n_clusters"))
    panels = [("silhouette_val", "Silhouette on validation (higher better)"),
              ("davies_bouldin_val", "Davies-Bouldin on validation (lower better)"),
              ("stability_ari", "Stability ARI (higher better)")]
    if extra_panel:
        panels.insert(0, extra_panel)
    fig, ax = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.6))
    for a, (col, panel_title) in zip(ax, panels):
        a.plot(best_per_k["n_clusters"], best_per_k[col], marker="o")
        a.axvline(best["n_clusters"], color="red", ls="--", lw=1)
        a.set_title(panel_title, fontsize=9); a.set_xlabel("k")
    ax[-1].axhline(MIN_STABILITY, color="grey", ls=":", lw=1)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(); fig.savefig(FIGURES / f"{name}_k_selection.png", dpi=150); plt.close(fig)

    # PCA view of the tuned clusters
    Zall = dense(final.named_steps["preprocess"].transform(task_data(both, "clustering")[0]))
    pca = PCA(n_components=2, random_state=SEED).fit(Zt)
    P = pca.transform(Zall)
    fig, a = plt.subplots(figsize=(6, 5))
    sc = a.scatter(P[:, 0], P[:, 1], c=labels, s=2, cmap="tab10", alpha=0.5)
    a.legend(*sc.legend_elements(), title="cluster", fontsize=7)
    a.set_xlabel("PC1"); a.set_ylabel("PC2")
    a.set_title(f"Tuned {title} (k={int(best['n_clusters'])}) in PCA space "
                f"({pca.explained_variance_ratio_.sum():.0%} of variance)", fontsize=9)
    fig.tight_layout(); fig.savefig(FIGURES / f"{name}_pca.png", dpi=150); plt.close(fig)

    if after_fit:
        after_fit(final, Zt, best_params)

    summary = {"algorithm": title,
               "search_space": search_space,
               "selection_rule": {"min_cluster_frac": MIN_CLUSTER_FRAC, "min_stability_ari": MIN_STABILITY,
                                  "min_k": MIN_K, "shuffles_to_pass": N_SHUFFLES, "then": "max validation silhouette, tie -> min validation Davies-Bouldin",
                                  "result": note},
               "baseline": _plain(baseline) if baseline else None, "tuned": _plain(tuned),
               "shuffle_checks": [{**plain(runs.loc[i]), "passed": n} for i, n in checks.items()],
               "cancellation_test": cancel_test, "seed": SEED}
    (ARTIFACTS / f"{name}_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nSaved {ARTIFACTS / (name + '.joblib')} and tables/figures under outputs/clustering/")
    return table
