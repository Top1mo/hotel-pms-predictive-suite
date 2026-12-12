"""XGBoost tuned for IsCanceled classification.

Tuning: RandomizedSearchCV (20 candidates) with 3-fold GroupKFold on the
TRAIN partition only, scored by PR-AUC (average precision). Identical
booking inputs stay in one fold, so no leakage between folds.
The winner is refit on all of train and reported on validation.
The test partition is not touched; it stays for final evaluation.

Run from the project root, after `python main.py prepare`:
    python -m src.classification.xgboost_tuned
"""
import json
import time
from pathlib import Path

from scipy.stats import loguniform, randint, uniform
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.classification.preprocessing import make_preprocessor
from src.data.prepare import load_partition
from src.data.splits import training_cv
from src.preprocessing.pipelines import task_data

# Search space: smaller learning rate + more trees than the baseline
# (lr 0.3, 100 trees), shallower trees, row/column sampling and
# regularisation to fight overfitting.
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
    search = RandomizedSearchCV(
        pipeline, PARAMS, n_iter=20, scoring="average_precision",
        cv=cv, random_state=42, n_jobs=1, refit=True)

    start = time.time()
    search.fit(X_train, y_train, groups=groups)
    search_seconds = round(time.time() - start, 1)

    best = search.best_estimator_
    pred = best.predict(X_val)
    proba = best.predict_proba(X_val)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_val, pred).ravel()

    names = (best.named_steps["preprocess"]
             .named_steps["columns"].get_feature_names_out())
    importances = best.named_steps["model"].feature_importances_
    top_features = [
        {"feature": str(name), "importance": round(float(score), 4)}
        for name, score in sorted(zip(names, importances),
                                  key=lambda pair: pair[1], reverse=True)[:10]
    ]

    report = {
        "model": "XGBoost tuned (RandomizedSearchCV, grouped CV on train, PR-AUC)",
        "best_params": {k.replace("model__", ""): (round(v, 4) if isinstance(v, float) else v)
                        for k, v in search.best_params_.items()},
        "best_cv_pr_auc": round(float(search.best_score_), 4),
        "train_rows": len(X_train),
        "validation_rows": len(X_val),
        "features": int(len(names)),
        "search_seconds": search_seconds,
        "validation": {
            "accuracy": round(accuracy_score(y_val, pred), 4),
            "precision": round(precision_score(y_val, pred), 4),
            "recall": round(recall_score(y_val, pred), 4),
            "f1": round(f1_score(y_val, pred), 4),
            "roc_auc": round(roc_auc_score(y_val, proba), 4),
            "pr_auc": round(average_precision_score(y_val, proba), 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp),
                                 "fn": int(fn), "tp": int(tp)},
        },
        "top_features": top_features,
    }
    print(json.dumps(report, indent=2))

    out = Path("outputs/classification/xgboost_tuned.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()