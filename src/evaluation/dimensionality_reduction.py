"""Controlled comparisons on validation only. These are outside model selection."""
from time import perf_counter
import joblib
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from src.data.prepare import ROOT,load_partition
from src.preprocessing.common import task_data
from src.classification.preprocessing import make_preprocessor
from src.classification import logistic_baseline,xgboost_baseline
from src.evaluation.classification import classification_metrics


def run():
    (ROOT/'artifacts/reduction').mkdir(parents=True,exist_ok=True)
    X,y = task_data(load_partition('train'),'classification')
    V,v = task_data(load_partition('validation'),'classification')
    rows = []
    for family, factory in [('logistic',logistic_baseline.estimator),('xgboost',xgboost_baseline.estimator)]:
        for kind in (['original','PCA','LDA'] if family=='logistic' else ['original','PCA']):
            reducer = {'original':'passthrough','PCA':PCA(.95,svd_solver='full'),
                       'LDA':LinearDiscriminantAnalysis(n_components=1)}[kind]
            pipe = Pipeline([('pre',make_preprocessor(scale=True,sparse=False)),('reduce',reducer),
                             ('model',factory())])
            start = perf_counter()
            pipe.fit(X,y)
            elapsed = perf_counter()-start
            score = pipe.predict_proba(V)[:,1]
            result = classification_metrics(v,score>=.5,score)
            rows.append(dict(model=family,representation=kind,seconds=elapsed,
                             width=pipe['model'].n_features_in_,**result))
            if kind=='PCA':
                ratios = reducer.explained_variance_ratio_
                pd.DataFrame(dict(component=range(1,len(ratios)+1),share=ratios,
                                  cumulative=np.cumsum(ratios))).to_csv(ROOT/'outputs/tables/variance.csv',index=False)
            if kind!='original':
                joblib.dump(pipe,ROOT/'artifacts/reduction'/f'{family}_{kind}.joblib',compress=3)
    pd.DataFrame(rows).to_csv(ROOT/'outputs/tables/reduction.csv',index=False)
