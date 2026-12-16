"""XGBoost tuned for IsCanceled classification (CSE382).

Tuning: RandomizedSearchCV (20 candidates), 3-fold GroupKFold on TRAIN
only, scored by PR-AUC. The same booking stays in one fold, so no leakage.
The winner is refit on all of train and reported on validation.
Test is not touched.

Run from the project root, after `python main.py prepare`:
    python -m src.classification.xgboost_tuned
"""
import json

from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.classification.model import classification_metrics, top_features
from src.classification.preprocessing import make_preprocessor
from src.data.prepare import load_partition
from src.data.splits import training_cv
from src.preprocessing.pipelines import task_data

# Search space: smaller learning rate + more trees than the baseline
# (lr 0.3, 100 trees), plus row/column sampling and regularisation.
PARAMS = {
    "model__n_estimators": randint(200, 700),
    "model__learning_rate": loguniform(0.02, 0.15),
    "model__max_depth": randint(3, 8),
    "model__min_child_weight": randint(1, 11),
    "model__subsample": uniform(0.7, 0.3),
    "model__colsample_bytree": uniform(0.6, 0.4),
    "model__reg_lambda": loguniform(0.5, 20),
}


def main():
    train = load_partition("train")
    validation = load_partition("validation")
    X_train, y_train = task_data(train, "classification")
    X_val, y_val = task_data(validation, "classification")
    cv, groups = training_cv(train, n_splits=3)

    pipeline = Pipeline([
        ("preprocess", make_preprocessor(scale=False)),
        ("model", XGBClassifier(random_state=42, n_jobs=-1,
                                tree_method="hist", eval_metric="logloss")),
    ])
    search = RandomizedSearchCV(pipeline, PARAMS, n_iter=20,
                                scoring="average_precision", cv=cv,
                                random_state=42, n_jobs=1, refit=True)
    search.fit(X_train, y_train, groups=groups)

    best = search.best_estimator_
    metrics = classification_metrics(y_val, best.predict(X_val),
                                     best.predict_proba(X_val)[:, 1])
    n_features, top = top_features(best)
    report = {
        "model": "XGBoost tuned",
        "best_params": {k.replace("model__", ""): (round(v, 4) if isinstance(v, float) else v)
                        for k, v in search.best_params_.items()},
        "best_cv_pr_auc": round(float(search.best_score_), 4),
        "train_rows": len(X_train),
        "validation_rows": len(X_val),
        "features": n_features,
        "validation": metrics,
        "top_features": top,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()