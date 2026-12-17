"""Checks for the clustering models (K-Means, GMM, Agglomerative) and the shared experiment engine."""
import joblib
import numpy as np
import pandas as pd

from src.clustering import agglomerative, experiment, gmm, kmeans, kmeans_core
from src.clustering.preprocessing import make_core_preprocessor

MODELS = (kmeans, gmm, agglomerative)


def test_selection_rule():
    # every model is chosen with the same rule
    assert experiment.MIN_K == 3
    assert experiment.MIN_CLUSTER_FRAC == 0.05
    assert experiment.MIN_STABILITY == 0.90


def test_search_spaces_tune_k_and_more():
    for module in MODELS:
        assert "n_clusters" in module.SEARCH_SPACE and len(module.SEARCH_SPACE) >= 2
        assert set(module.BASELINE) == set(module.SEARCH_SPACE)


def test_agglomerative_assigns_new_rows():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.1, (60, 2)), rng.normal(5, 0.1, (60, 2))])
    model = agglomerative.SampledAgglomerative(n_clusters=2, sample_size=50).fit(X)
    new = model.predict(np.array([[0.0, 0.0], [5.0, 5.0]]))
    assert len(set(new)) == 2                     # far-apart points go to different clusters
    assert len(model.labels_) == len(X)


def test_builders_make_the_requested_k():
    assert gmm.build(gmm.BASELINE).n_components == 8
    assert kmeans.build(kmeans.BASELINE).n_clusters == 8
    assert agglomerative.build(agglomerative.BASELINE).n_clusters == 2


def test_agglomerative_model_saves_under_its_module(tmp_path):
    # Saved under "__main__" the model could not be loaded by the app ("Can't get attribute")
    model = agglomerative.build(agglomerative.BASELINE)
    assert type(model).__module__ == "src.clustering.agglomerative"
    joblib.dump(model, tmp_path / "m.joblib")
    assert type(joblib.load(tmp_path / "m.joblib")).__name__ == "SampledAgglomerative"


def test_agglomerative_graph_mode_uses_all_rows():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 0.1, (60, 2)), rng.normal(5, 0.1, (60, 2))])
    model = agglomerative.build({"n_clusters": 2, "linkage_metric": "ward/euclidean+graph5"}).fit(X)
    assert model.n_neighbors == 5 and len(model.labels_) == len(X)
    assert len(set(model.predict(np.array([[0.0, 0.0], [5.0, 5.0]])))) == 2


def test_cancellation_test_detects_a_difference():
    both = pd.DataFrame({"IsCanceled": [1] * 50 + [0] * 50})
    labels = np.array([0] * 50 + [1] * 50)
    result = experiment.cancellation_test(both, labels)
    assert result["significant"] and result["cancel_rate_per_cluster"] == {"0": 1.0, "1": 0.0}


def test_core_model_uses_six_columns():
    booking = {"LeadTime": 8, "ArrivalDateYear": 2017, "ArrivalDateMonth": "March", "ArrivalDateDayOfMonth": 14,
               "StaysInWeekendNights": 0, "StaysInWeekNights": 1, "Adults": 1, "Children": 0, "Babies": 0,
               "PreviousCancellations": 0, "PreviousBookingsNotCanceled": 0, "Company": None}
    X = pd.DataFrame([booking] * 3)
    assert make_core_preprocessor().fit_transform(X).shape == (3, 6)
    assert kmeans_core.SEARCH_SPACE == kmeans.SEARCH_SPACE      # only the features differ
