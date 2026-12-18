"""Unoptimized forest with deterministic sampling."""
from sklearn.ensemble import RandomForestClassifier


def estimator():
    return RandomForestClassifier(random_state=42, n_jobs=4)
