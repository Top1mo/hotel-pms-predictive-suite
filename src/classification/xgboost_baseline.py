"""XGBoost baseline for IsCanceled classification (CSE382).

Baseline = XGBoost with default hyperparameters, no tuning.
Protocol: fit on train, report on validation. Test is not touched.

Run from the project root, after `python main.py prepare`:
    python -m src.classification.xgboost_baseline
"""
import json

from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.classification.model import classification_metrics, top_features
from src.classification.preprocessing import make_preprocessor
from src.data.prepare import load_partition
from src.preprocessing.pipelines import task_data
def main():
    train = load_partition("train")
    validation = load_partition("validation")
    X_train, y_train = task_data(train, "classification")
    X_val, y_val = task_data(validation, "classification")

    # Defaults, written out so the baseline is the same on every machine.
    # scale=False: trees do not need scaled features.
    model = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.3,
                          subsample=1.0, colsample_bytree=1.0, reg_lambda=1.0,
                          random_state=42, n_jobs=-1, tree_method="hist")
    pipeline = Pipeline([("preprocess", make_preprocessor(scale=False)),
                         ("model", model)])
    pipeline.fit(X_train, y_train)

    metrics = classification_metrics(y_val, pipeline.predict(X_val),
                                     pipeline.predict_proba(X_val)[:, 1])
    n_features, top = top_features(pipeline)
    report = {
        "model": "XGBoost baseline",
        "params": {k: model.get_params()[k] for k in
                   ("n_estimators", "max_depth", "learning_rate",
                    "subsample", "colsample_bytree", "reg_lambda")},
        "train_rows": len(X_train),
        "validation_rows": len(X_val),
        "features": n_features,
        "validation": metrics,
        "top_features": top,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()