import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import json
import joblib
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay
from src.classification.model import RUNS
from src.data.prepare import ROOT,load_partition
from src.preprocessing.common import task_data

TABLES = ROOT/'outputs/tables'


def classification_metrics(y_true, y_pred, y_score):
    """Return binary classification metrics with cancellation as the positive class."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_score = np.asarray(y_score)
    if not np.isin(y_true, [0, 1]).all() or set(np.unique(y_true)) != {0, 1}:
        raise ValueError("Evaluation data must contain both binary classes 0 and 1.")

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "confusion_matrix_labels": ["not_canceled", "canceled"],
    }


def select():
    validation = pd.read_csv(TABLES/'validation.csv')
    winner = validation.loc[validation.pr_auc.idxmax()]
    choice = dict(run=winner.run,criterion='Highest validation average precision',threshold=.5,
                  validation_ap=float(winner.pr_auc))
    (TABLES/'selection.json').write_text(json.dumps(choice,indent=2))
    return choice


def evaluate():
    selection = json.loads((TABLES/'selection.json').read_text())
    X,y = task_data(load_partition('test'),'classification')
    rows = []
    out = ROOT/'outputs/figures'
    out.mkdir(parents=True,exist_ok=True)
    cm,axes = plt.subplots(2,3,figsize=(12,7),layout='constrained')
    curves,(roc,pr) = plt.subplots(1,2,figsize=(14,6),layout='constrained')
    for name,ax in zip(RUNS,axes.flat):
        pipe = joblib.load(ROOT/'artifacts/classification'/f'{name}.joblib')
        score = pipe.predict_proba(X)[:,1]
        pred = (score>=selection['threshold']).astype(int)
        rows.append(dict(run=name,selected=name==selection['run'],**classification_metrics(y,pred,score)))
        title = name.replace('_',' ').title()
        ConfusionMatrixDisplay.from_predictions(y,pred,ax=ax,colorbar=False,cmap='Blues',values_format='d')
        ax.set_title(title)
        RocCurveDisplay.from_predictions(y,score,ax=roc,name=title)
        PrecisionRecallDisplay.from_predictions(y,score,ax=pr,name=title)
    roc.set_title('Test ROC curves')
    pr.set_title('Test precision and recall')
    cm.savefig(out/'test_matrices.png',dpi=140)
    curves.savefig(out/'test_curves.png',dpi=140)
    plt.close('all')
    pd.DataFrame(rows).to_csv(TABLES/'test.csv',index=False)


def export_importance():
    """Rank within each model. Coefficients and tree gain use different units."""
    rows = []
    for name in RUNS:
        pipe = joblib.load(ROOT/'artifacts/classification'/f'{name}.joblib')
        columns = pipe['pre']['columns'].get_feature_names_out()
        model = pipe['model']
        if hasattr(model, 'coef_'):
            values = model.coef_[0]
            metric = 'coefficient'
        else:
            values = model.feature_importances_
            metric = 'gain' if name.startswith('xgboost') else 'impurity decrease'
        for rank, i in enumerate(np.argsort(-np.abs(values))[:5], 1):
            rows.append(dict(run=name, rank=rank, feature=columns[i], metric=metric, value=values[i]))
    pd.DataFrame(rows).to_csv(TABLES/'top_features.csv', index=False)
