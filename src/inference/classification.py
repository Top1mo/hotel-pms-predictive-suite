import joblib
import pandas as pd
from src.classification.model import RUNS
from src.data.prepare import ROOT
from src.data.loader import CATEGORICAL_COLUMNS
from src.preprocessing.common import SOURCE_FEATURES
from src.preprocessing.cleaning import normalize_categories, eligible_rows


def predict(path, runs=RUNS):
    raw = normalize_categories(pd.read_csv(path, dtype={c: 'string' for c in CATEGORICAL_COLUMNS}))
    missing = set(SOURCE_FEATURES) - set(raw.columns)
    if missing:
        raise ValueError(f'Missing inputs {sorted(missing)}')
    if raw.empty or len(eligible_rows(raw)) != len(raw):
        raise ValueError('Provide bookings with at least one guest.')
    out = pd.DataFrame(index=raw.index)
    for name in runs:
        file = ROOT/'artifacts/classification'/f'{name}.joblib'
        if not file.exists():
            raise FileNotFoundError('Run python main.py train first.')
        pipe = joblib.load(file)
        scores = pipe.predict_proba(raw[SOURCE_FEATURES])[:, 1]
        out[name+'_score'] = scores
        out[name+'_flag'] = (scores >= .5).astype(int)
    return out
