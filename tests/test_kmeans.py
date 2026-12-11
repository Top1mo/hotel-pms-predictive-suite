"""K-Means checks."""
from src.clustering import kmeans
from src.clustering.preprocessing import CLUSTER_NUMERIC, CLUSTER_CYCLIC, CLUSTER_FLAGS, CLUSTER_CATEGORICAL

LEAKY = {"IsCanceled", "ADR", "ReservationStatus", "ReservationStatusDate", "AssignedRoomType",
         "BookingChanges", "DaysInWaitingList", "Country", "Agent", "Company"}


def test_no_outcome_or_lifecycle_features():
    used = set(CLUSTER_NUMERIC + CLUSTER_CYCLIC + CLUSTER_FLAGS + CLUSTER_CATEGORICAL)
    assert not used & LEAKY


def test_selection_rule_is_unsupervised():
    assert kmeans.MIN_K >= 2 and 0 < kmeans.MIN_CLUSTER_FRAC < 0.5 and 0 < kmeans.MIN_STABILITY <= 1
    assert set(kmeans.SEARCH_SPACE) == {"n_clusters", "init", "n_init"}
