"""Single entry point for task preprocessing; fit within each cross-validation training fold.

Each task keeps its own preprocessing in its own folder:
    src/regression/preprocessing.py      -> regression sub-team
    src/classification/preprocessing.py  -> classification sub-team
    src/clustering/preprocessing.py      -> clustering sub-team
Shared pieces live in src/preprocessing/common.py.

make_preprocessor(task) and make_model_pipeline(task, estimator) keep working exactly as
before, so prepare.py, splits.py, the tests and the app do not need to change.
"""
from sklearn.pipeline import Pipeline

from src.preprocessing.common import (SOURCE_FEATURES, TARGETS, TASKS,  # noqa: F401 (re-exported)
                                      task_data, category_strings)
from src.regression import preprocessing as regression
from src.classification import preprocessing as classification
from src.clustering import preprocessing as clustering

# Kept for code that still imports these names from here
NUMERIC = regression.NUMERIC
CATEGORICAL = regression.CATEGORICAL
CLUSTER_NUMERIC = clustering.CLUSTER_NUMERIC
CLUSTER_CATEGORICAL = clustering.CLUSTER_CATEGORICAL

PREPROCESSORS = {'regression': regression.make_preprocessor,
                 'classification': classification.make_preprocessor,
                 'clustering': clustering.make_preprocessor}


def make_preprocessor(task, scale=True):
    if task not in TASKS:
        raise ValueError(f'Unknown task: {task}')
    return PREPROCESSORS[task](scale)


def make_model_pipeline(task, estimator, scale=True):
    return Pipeline([('preprocess', make_preprocessor(task, scale)), ('model', estimator)])
