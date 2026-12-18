"""One registry and a shared fitting protocol for all six runs."""
from sklearn.model_selection import GridSearchCV, ParameterGrid, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from src.classification import logistic_baseline, random_forest_baseline, xgboost_baseline
from src.classification.preprocessing import make_preprocessor
from src.tuning import logistic_tuned, random_forest_tuned, xgboost_tuned

MODELS = {
    'logistic': (logistic_baseline.estimator, ParameterGrid(logistic_tuned.GRID)),
    'random_forest': (random_forest_baseline.estimator, random_forest_tuned.CANDIDATES),
    'xgboost': (xgboost_baseline.estimator, xgboost_tuned.PARAMS),
}
RUNS = [f'{family}_{variant}' for family in MODELS for variant in ('baseline', 'tuned')]


def build_search(family, variant, cv):
    factory, candidates = MODELS[family]
    pre = make_preprocessor(scale=family == 'logistic', sparse=family != 'random_forest')
    pipe = Pipeline([('pre', pre), ('model', factory())])
    settings = dict(scoring='average_precision', cv=cv, refit=True, error_score='raise')
    if family == 'xgboost' and variant == 'tuned':
        pipe.set_params(model__eval_metric='logloss')
        return RandomizedSearchCV(pipe, candidates, n_iter=20, random_state=42,
                                  n_jobs=3, **settings)
    options = [{}] if variant == 'baseline' else candidates
    grid = [{'model__'+k: [v] for k, v in opt.items()} for opt in options]
    return GridSearchCV(pipe, grid, **settings)
