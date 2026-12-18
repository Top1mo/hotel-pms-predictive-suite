"""Compare feature representations using the team's train and validation splits."""
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, mean_absolute_error, precision_score, r2_score,
                             recall_score, roc_auc_score, root_mean_squared_error)
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.data.prepare import ROOT, load_partition
from src.data.splits import booking_groups
from src.preprocessing.pipelines import make_preprocessor, task_data

OUTPUT = ROOT / "outputs" / "pca"
TARGET_VARIANCE = 0.95


def build(task, representation):
    # Centered PCA and SVD-based LDA need dense input. Keep the same format in controls.
    prep = make_preprocessor(task, scale=True).set_params(columns__sparse_threshold=0.0)
    if task == "classification":
        model = LogisticRegression(max_iter=1000, random_state=42)
    else:
        model = Ridge(alpha=1.0)
    if representation == "pca":
        reducer = PCA(n_components=TARGET_VARIANCE, svd_solver="full")
    elif representation == "lda" and task == "classification":
        reducer = LinearDiscriminantAnalysis(n_components=1, solver="svd")
    elif representation == "original":
        reducer = "passthrough"
    else:
        raise ValueError("Unsupported representation for this task")
    return Pipeline([("preprocess", prep), ("reduce", reducer), ("model", model)])


def evaluate(pipe, task, X, y):
    pred = pipe.predict(X)
    if task == "regression":
        return dict(mae=mean_absolute_error(y, pred), rmse=root_mean_squared_error(y, pred),
                    r2=r2_score(y, pred))
    prob = pipe.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred),
                recall=recall_score(y, pred), f1=f1_score(y, pred),
                roc_auc=roc_auc_score(y, prob), average_precision=average_precision_score(y, prob),
                tn=tn, fp=fp, fn=fn, tp=tp)


def compare(train, valid, output, artifacts):
    if booking_groups(train).isin(booking_groups(valid)).any():
        raise ValueError("Overlapping train and validation booking groups")
    output.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    for task in ("regression", "classification"):
        X, y = task_data(train, task)
        V, target = task_data(valid, task)
        rows = []
        formats = ["original", "pca"]
        if task == "classification":
            formats.append("lda")
        for name in formats:
            pipe = build(task, name).fit(X, y)
            model = pipe.named_steps["model"]
            row = dict(model=type(model).__name__, representation=name, train_rows=len(X),
                       validation_rows=len(V), dimensions=model.n_features_in_)
            if name == "pca":
                pca = pipe.named_steps["reduce"]
                variance = pca.explained_variance_ratio_
                row["variance_retained"] = variance.sum()
                pd.DataFrame(dict(component=np.arange(1, len(variance)+1),
                                  fraction=variance, cumulative=variance.cumsum())).to_csv(
                    output / f"{task}_variance.csv", index=False)
            row.update(evaluate(pipe, task, V, target))
            rows.append(row)
            path = artifacts / f"comparison_{task}_{name}.joblib"
            joblib.dump(pipe, path, compress=3)
            sample = V.head(10)
            np.testing.assert_allclose(pipe.predict(sample), joblib.load(path).predict(sample))
            print(row, flush=True)
        pd.DataFrame(rows).to_csv(output / f"{task}.csv", index=False)


def main():
    with threadpool_limits(limits=2):
        compare(load_partition("train"), load_partition("validation"), OUTPUT, ROOT / "artifacts")


if __name__ == "__main__":
    main()
