"""Clustering inference: which customer segment is a new booking? Run: python -m src.inference.clustering

Used by the app: predict_segment(booking) loads artifacts/clustering/kmeans.joblib (the tuned K-Means).
"""
import joblib
import pandas as pd

from src.clustering.experiment import ARTIFACTS, TABLES
from src.preprocessing.pipelines import SOURCE_FEATURES

MODEL = "kmeans"          # which saved clustering model to use


def segment_names(profile):
    """Give each cluster a name from what stands out in its averages."""
    names = {}
    solo = profile["adults"].idxmin()                       # fewest adults
    names[solo] = "Solo travellers"
    rest = profile.drop(index=solo)
    last_minute = rest["lead_time"].idxmin()                # books latest
    names[last_minute] = "Last-minute short stays"
    for c in rest.drop(index=last_minute).index:            # whoever is left books early
        names[c] = "Early planners"
    return names


def predict_segment(booking):
    """booking: dict with the booking-time columns. Returns (cluster number, name, its profile)."""
    model = joblib.load(ARTIFACTS / f"{MODEL}.joblib")
    profile = pd.read_csv(TABLES / f"{MODEL}_profiles.csv", index_col="cluster")
    X = pd.DataFrame([booking]).reindex(columns=SOURCE_FEATURES)
    cluster = int(model.predict(X)[0])
    return cluster, segment_names(profile)[cluster], profile.loc[cluster]


if __name__ == "__main__":
    # Example: a booking the TA might type in
    new_booking = {
        "LeadTime": 8, "ArrivalDateYear": 2017, "ArrivalDateMonth": "March", "ArrivalDateDayOfMonth": 14,
        "StaysInWeekendNights": 0, "StaysInWeekNights": 1,
        "Adults": 1, "Children": 0, "Babies": 0,
        "Meal": "BB", "Country": "PRT", "MarketSegment": "Corporate", "DistributionChannel": "Corporate",
        "IsRepeatedGuest": 1, "PreviousCancellations": 0, "PreviousBookingsNotCanceled": 2,
        "ReservedRoomType": "A", "Agent": None, "Company": "40", "CustomerType": "Transient",
    }
    cluster, name, profile = predict_segment(new_booking)
    print(f"New booking -> cluster {cluster}: {name}")
    print("\nWhat this group looks like on average:")
    print(profile[["share", "lead_time", "nights", "adults", "children", "adr_after", "cancel_rate_after"]].round(2).to_string())
