"""Predict hotel ADR. Run python -m src.regression.random_forest after prepare."""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV

from src.data.prepare import ROOT, load_partition
from src.data.splits import booking_groups, training_cv
from src.preprocessing.pipelines import make_model_pipeline, task_data

OUTPUT = ROOT / "outputs" / "regression" / "random_forest"
MODEL = ROOT / "artifacts" / "random_forest_adr.joblib"
GRID = {
    "model__max_depth": [16, None],
    "model__min_samples_leaf": [1, 4],
    "model__max_features": [0.5, 0.8],
}


def pipeline(jobs):
    forest = RandomForestRegressor(random_state=42, n_jobs=jobs)
    # Dense input is faster for this forest with only 152 encoded training columns.
    model = make_model_pipeline("regression", forest, scale=False)
    return model.set_params(preprocess__columns__sparse_threshold=0.0)


def partition(name):
    # Use the same eligibility rule as the team's Ridge notebook.
    return task_data(load_partition(name), "regression")


def metrics(model, X, y):
    pred = model.predict(X)
    return {
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(root_mean_squared_error(y, pred)),
        "R2": float(r2_score(y, pred)),
    }


def check_groups(left, right):
    if booking_groups(left).isin(booking_groups(right)).any():
        raise ValueError("Booking groups overlap. Regenerate partitions with main.py prepare.")


def save_model(model, X):
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL, compress=3)
    sample = X.head(5)
    if not np.allclose(model.predict(sample), joblib.load(MODEL).predict(sample)):
        raise RuntimeError("Saved pipeline failed prediction round trip.")


def tune(jobs):
    if (OUTPUT / "test.json").exists():
        raise RuntimeError("Test results exist. Do not tune against a seen test set.")
    X, y = partition("train")
    valid, target = partition("validation")
    check_groups(X, valid)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    print(f"Fitting baseline on {len(X)} bookings...", flush=True)
    baseline = pipeline(jobs).fit(X, y)
    scores = {"baseline": metrics(baseline, valid, target)}
    print("Baseline", scores["baseline"], flush=True)
    del baseline

    # Preprocessing is fitted separately inside each fold. Parallelize trees only.
    cv, groups = training_cv(X, n_splits=3)
    search = GridSearchCV(pipeline(jobs), GRID, cv=cv, scoring="neg_root_mean_squared_error",
                          n_jobs=1, error_score="raise", verbose=2)
    search.fit(X, y, groups=groups)
    results = pd.DataFrame(search.cv_results_)
    results["mean_cv_rmse"] = -results["mean_test_score"]
    results["std_cv_rmse"] = results["std_test_score"]
    results[["params", "mean_cv_rmse", "std_cv_rmse", "rank_test_score"]].sort_values(
        "rank_test_score").to_csv(OUTPUT / "search.csv", index=False)
    scores["tuned"] = metrics(search.best_estimator_, valid, target)
    pd.DataFrame.from_dict(scores, orient="index").to_csv(
        OUTPUT / "validation.csv", index_label="configuration")
    winner = min(scores, key=lambda key: scores[key]["RMSE"])
    params = search.best_params_ if winner == "tuned" else {}
    best = search.best_estimator_ if params else pipeline(jobs).fit(X, y)
    save_model(best, valid)
    report = dict(train_rows=len(X), validation_rows=len(valid), validation=scores,
                  best_cv_rmse=-float(search.best_score_), best_cv_params=search.best_params_,
                  selected=winner, selected_params=params)
    (OUTPUT / "selection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def finalize(jobs):
    # Freeze the selection before reading any test observations.
    path = OUTPUT / "test.json"
    if path.exists():
        print(path.read_text(encoding="utf-8"))
        return
    selection = json.loads((OUTPUT / "selection.json").read_text(encoding="utf-8"))
    X, y = partition("train")
    valid, target = partition("validation")
    check_groups(X, valid)
    full = pd.concat([X, valid])
    model = pipeline(jobs).set_params(**selection["selected_params"])
    model.fit(full, pd.concat([y, target]))
    save_model(model, full)
    test, actual = partition("test")
    check_groups(full, test)
    result = dict(selected=selection["selected"], fit_rows=len(full), test_rows=len(test),
                  test=metrics(model, test, actual))
    with path.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2, help="Parallel trees, -1 uses all cores")
    parser.add_argument("--final", action="store_true",
                        help="Refit the frozen selection and evaluate the held-out test once")
    args = parser.parse_args()
    if args.final:
        finalize(args.jobs)
    else:
        tune(args.jobs)


