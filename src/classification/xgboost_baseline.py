"""XGBoost baseline for IsCanceled classification.

Baseline means: XGBoost default hyperparameters, no tuning yet.
Protocol: fit on the training partition, report on validation.
The test partition is not touched; it stays for final evaluation.

Run from the project root, after `python main.py prepare`:
    python -m src.classification.xgboost_baseline
"""
import json
import time
from pathlib import Path

from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.classification.preprocessing import make_preprocessor
from src.data.prepare import load_partition
from src.preprocessing.pipelines import task_data


def main():
    train = load_partition("train")
    validation = load_partition("validation")
    X_train, y_train = task_data(train, "classification")
    X_val, y_val = task_data(validation, "classification")

    # XGBoost default settings, written out explicitly so the baseline is
    # reproducible across versions. scale=False: trees do not need scaling.
    model = XGBClassifier(
        n_estimators=100, max_depth=6, learning_rate=0.3,
        subsample=1.0, colsample_bytree=1.0, reg_lambda=1.0,
        random_state=42, n_jobs=-1, tree_method="hist")
    pipeline = Pipeline([
        ("preprocess", make_preprocessor(scale=False)),
        ("model", model),
    ])

    start = time.time()
    pipeline.fit(X_train, y_train)
    train_seconds = round(time.time() - start, 1)

    pred = pipeline.predict(X_val)
    proba = pipeline.predict_proba(X_val)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_val, pred).ravel()

    # Which features the trees relied on most (gain-based importance).
    # BookingFeatures has no get_feature_names_out, so ask the column step.
    names = (pipeline.named_steps["preprocess"]
             .named_steps["columns"].get_feature_names_out())
    importances = pipeline.named_steps["model"].feature_importances_
    top_features = [
        {"feature": str(name), "importance": round(float(score), 4)}
        for name, score in sorted(zip(names, importances),
                                  key=lambda pair: pair[1], reverse=True)[:10]
    ]

    report = {
        "model": "XGBoost baseline (default hyperparameters)",
        "params": {k: model.get_params()[k] for k in
                   ("n_estimators", "max_depth", "learning_rate",
                    "subsample", "colsample_bytree", "reg_lambda")},
        "train_rows": len(X_train),
        "validation_rows": len(X_val),
        "features": int(len(names)),
        "train_seconds": train_seconds,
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

    out = Path("outputs/classification/xgboost_baseline.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()