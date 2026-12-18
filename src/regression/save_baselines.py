"""Save the BASELINE (untuned) regression pipelines next to the tuned ones, for the app.

Run (after `python main.py prepare`):  python -m src.regression.save_baselines

The notebooks and random_forest.py save only the final TUNED model of each algorithm. This script
rebuilds each baseline exactly as they define it and fits it the same way as their final model
(train + validation), so the app can compare baseline and tuned predictions:

    Ridge          Ridge(alpha=1.0), scaled                -> artifacts/regression/ridge_baseline.joblib
    XGBoost        XGBRegressor defaults (random_state=42)  -> artifacts/regression/xgboost_baseline.joblib
    Random Forest  RandomForestRegressor defaults           -> artifacts/regression/random_forest_adr_baseline.joblib

Linear Regression has no hyperparameters, so it has no separate baseline.
The test split is never used here, and no result table is changed.
"""
import joblib
import pandas as pd
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from src.data.prepare import ROOT, load_partition
from src.preprocessing.pipelines import make_model_pipeline, task_data
from src.regression import random_forest

ARTIFACTS = ROOT / "artifacts" / "regression"     # all regression models in one folder

BASELINES = {
    "ridge_baseline": lambda: make_model_pipeline("regression", Ridge(alpha=1.0), scale=True),
    "xgboost_baseline": lambda: make_model_pipeline(
        "regression", XGBRegressor(random_state=42, n_jobs=-1), scale=False),
    "random_forest_adr_baseline": lambda: random_forest.pipeline(-1),
}


def main():
    X_train, y_train = task_data(load_partition("train"), "regression")
    X_val, y_val = task_data(load_partition("validation"), "regression")
    X_full, y_full = pd.concat([X_train, X_val]), pd.concat([y_train, y_val])
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    for name, build in BASELINES.items():
        print(f"Fitting {name} on {len(X_full):,} bookings ...", flush=True)
        model = build().fit(X_full, y_full)
        joblib.dump(model, ARTIFACTS / f"{name}.joblib", compress=3)
        print(f"  saved artifacts/regression/{name}.joblib")


if __name__ == "__main__":
    main()
