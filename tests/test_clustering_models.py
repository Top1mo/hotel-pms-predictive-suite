"""Checks for the clustering models (K-Means, GMM, Agglomerative: baseline + tuned files) and the engine."""
import joblib
import numpy as np
import pandas as pd

from src.clustering import (agglomerative_baseline, agglomerative_tuned, experiment, gmm_baseline, gmm_tuned,
                            kmeans_baseline, kmeans_tuned, preprocessing)

PAIRS = [(kmeans_baseline, kmeans_tuned), (gmm_baseline, gmm_tuned), (agglomerative_baseline, agglomerative_tuned)]


def test_selection_rule():
    # every model is chosen with the same rule
    assert experiment.MIN_K == 3
    assert experiment.MIN_CLUSTER_FRAC == 0.05
    assert experiment.MIN_STABILITY == 0.90


def test_baseline_and_tuned_files_match():
    for base, tuned in PAIRS:
        assert tuned.build is base.build                      # same model code -> fair comparison
        assert tuned.NAME == base.NAME                        # outputs go together
        assert "n_clusters" in tuned.SEARCH_SPACE and len(tuned.SEARCH_SPACE) >= 2
        assert set(base.BASELINE) == set(tuned.SEARCH_SPACE)  # baseline sets every tuned hyperparameter


def test_builders_make_the_requested_k():
    assert gmm_baseline.build(gmm_baseline.BASELINE).n_components == 8
    assert kmeans_baseline.build(kmeans_baseline.BASELINE).n_clusters == 8
    assert agglomerative_baseline.build(agglomerative_baseline.BASELINE).n_clusters == 2


def test_agglomerative_assigns_new_rows():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.1, (60, 2)), rng.normal(5, 0.1, (60, 2))])
    model = agglomerative_baseline.SampledAgglomerative(n_clusters=2, sample_size=50).fit(X)
    new = model.predict(np.array([[0.0, 0.0], [5.0, 5.0]]))
    assert len(set(new)) == 2                     # far-apart points go to different clusters
    assert len(model.labels_) == len(X)


def test_agglomerative_model_saves_under_its_module(tmp_path):
    # Saved under "__main__" the model could not be loaded by the app ("Can't get attribute")
    model = agglomerative_baseline.build(agglomerative_baseline.BASELINE)
    assert type(model).__module__ == "src.clustering.agglomerative_baseline"
    joblib.dump(model, tmp_path / "m.joblib")
    assert type(joblib.load(tmp_path / "m.joblib")).__name__ == "SampledAgglomerative"


def test_agglomerative_graph_mode_uses_all_rows():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.1, (60, 2)), rng.normal(5, 0.1, (60, 2))])
    model = agglomerative_baseline.build({"n_clusters": 2, "linkage_metric": "ward/euclidean+graph5"}).fit(X)
    assert model.n_neighbors == 5 and len(model.labels_) == len(X)
    assert len(set(model.predict(np.array([[0.0, 0.0], [5.0, 5.0]])))) == 2


def test_cancellation_test_detects_a_difference():
    both = pd.DataFrame({"IsCanceled": [1] * 50 + [0] * 50})
    labels = np.array([0] * 50 + [1] * 50)
    result = experiment.cancellation_test(both, labels)
    assert result["significant"] and result["cancel_rate_per_cluster"] == {"0": 1.0, "1": 0.0}


def test_no_outcome_or_lifecycle_features():
    leaky = {"IsCanceled", "ADR", "ReservationStatus", "ReservationStatusDate", "AssignedRoomType",
             "BookingChanges", "DaysInWaitingList", "Country", "Agent", "Company"}
    used = set(preprocessing.CLUSTER_NUMERIC + preprocessing.CLUSTER_FLAGS + preprocessing.CLUSTER_CATEGORICAL)
    assert not used & leaky


def test_shuffle_check_rejects_an_unreliable_winner():
    runs = pd.DataFrame({"n_clusters": [3, 4], "silhouette_val": [0.3, 0.2], "davies_bouldin_val": [1.0, 1.0],
                         "smallest_cluster": [0.2, 0.2], "passes_rule": [True, True]})
    best, _, checks = experiment.select_best(runs, lambda row: 2 if row["n_clusters"] == 3 else experiment.N_SHUFFLES)
    assert best["n_clusters"] == 4 and checks == {0: 2, 1: experiment.N_SHUFFLES}
    best, note, _ = experiment.select_best(runs, lambda row: 0)     # nothing is reliable -> best one, and say so
    assert best["n_clusters"] == 3 and "not reliable" in note


def test_run_all_order():
    from src.clustering import run_all
    order = run_all.steps()
    for algo in run_all.ALGORITHMS:
        assert order.index(f"{algo}_baseline") < order.index(f"{algo}_tuned")   # tuned reads the baseline results
    assert order[-1] == "compare_models"


def test_agglomerative_ignores_row_order():
    # identical bookings used to be merged in arrival order, so shuffling the rows changed the tree
    rng = np.random.default_rng(0)
    X = np.round(np.vstack([rng.normal(c, 1, (150, 3)) for c in (0, 4, 8)]))    # many identical rows
    for linkage_metric in ("ward/euclidean", "ward/euclidean+graph10"):
        params = {"n_clusters": 3, "linkage_metric": linkage_metric}
        base = agglomerative_baseline.build(params).fit(X).labels_
        perm = rng.permutation(len(X))
        assert (agglomerative_baseline.build(params).fit(X[perm]).labels_ == base[perm]).all()


def test_one_cluster_setting_is_scored_as_failing():
    # a setting that puts every row in one cluster must not crash the search; it simply fails the rule
    class OneCluster:
        def predict(self, X):
            return np.zeros(len(X), dtype=int)
    Z = np.random.default_rng(0).normal(size=(50, 3))
    row = experiment.scores(OneCluster(), Z, Z, np.zeros(50, dtype=int))
    assert row["n_found"] == 1 and np.isnan(row["silhouette_val"])
