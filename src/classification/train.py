from time import perf_counter
import json
import joblib
import pandas as pd
from src.classification.model import MODELS, build_search
from src.data.prepare import ROOT, prepare, load_partition
from src.data.splits import training_cv
from src.preprocessing.common import task_data
from src.evaluation.classification import classification_metrics


def train():
    prepare()
    frame = load_partition('train')
    X, y = task_data(frame, 'classification')
    V, actual = task_data(load_partition('validation'), 'classification')
    cv, groups = training_cv(frame, 3)
    tables = ROOT/'outputs'/'tables'
    tables.mkdir(parents=True, exist_ok=True)
    (ROOT/'artifacts/classification').mkdir(parents=True, exist_ok=True)
    rows, trials, schema = [], [], None
    for family in MODELS:
        for variant in ('baseline', 'tuned'):
            name = f'{family}_{variant}'
            print(name, flush=True)
            search = build_search(family, variant, cv)
            start = perf_counter()
            search.fit(X, y, groups=groups)
            model = search.best_estimator_
            names = list(model['pre']['columns'].get_feature_names_out())
            if len(names) != 154 or (schema is not None and names != schema):
                raise ValueError(f'{name} has an unexpected feature schema ({len(names)})')
            schema = names
            scores = model.predict_proba(V)[:, 1]
            metrics = classification_metrics(actual, scores >= .5, scores)
            results = search.cv_results_
            for i, params in enumerate(results['params']):
                trials.append(dict(run=name, parameters=json.dumps(params, default=float),
                                   selected=i == search.best_index_, mean_ap=results['mean_test_score'][i],
                                   **{f'fold_{j+1}': results[f'split{j}_test_score'][i] for j in range(3)}))
            rows.append(dict(run=name, features=len(names), seconds=perf_counter()-start, fit_seconds=search.refit_time_, cv_ap=search.best_score_,
                             parameters=json.dumps(search.best_params_, default=float), **metrics))
            joblib.dump(model, ROOT/'artifacts/classification'/f'{name}.joblib', compress=3)
    pd.DataFrame(rows).to_csv(tables/'validation.csv', index=False)
    pd.DataFrame(trials).to_csv(tables/'training_cv.csv', index=False)
    pd.DataFrame({'feature': schema}).to_csv(tables/'features.csv', index=False)


if __name__ == '__main__':
    train()
