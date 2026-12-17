"""K-Means on the smaller "core" feature set (extra model). Run: python -m src.clustering.kmeans_core

Same search, baseline and selection rule as kmeans.py; ONLY the input features differ:
6 columns (LeadTime, Total_Stay_Nights, Total_Guests, month sin/cos, Is_Family) instead of 32.
Removed: the one-hot categories (Meal, MarketSegment, CustomerType, ReservedRoomType) and the flags
IsRepeatedGuest, Has_Company, Has_Prev_Cancellation, Has_Prev_Booking.

Result: better-separated clusters (higher silhouette, more stable), but different groups -
no separate Families group - so the app (predict_segment.py) keeps using kmeans.py.
"""
from src.clustering.experiment import run_experiment
from src.clustering.kmeans import BASELINE, SEARCH_SPACE, build, inertia
from src.clustering.preprocessing import make_core_preprocessor

NAME = "kmeans_core"   # prefix of every output file


def run():
    return run_experiment(NAME, "K-Means, core features", SEARCH_SPACE, build, BASELINE,
                          extra=inertia, extra_panel=("inertia", "Elbow (inertia, lower better)"),
                          make_pre=make_core_preprocessor)


if __name__ == "__main__":
    run()
