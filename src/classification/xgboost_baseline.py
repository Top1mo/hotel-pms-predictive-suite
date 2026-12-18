"""Explicit baseline from Classification commit 535b49e with bounded CPU use."""
from xgboost import XGBClassifier


def estimator():
    return XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.3,
                         subsample=1.0, colsample_bytree=1.0, reg_lambda=1.0,
                         random_state=42, n_jobs=2, tree_method="hist")
