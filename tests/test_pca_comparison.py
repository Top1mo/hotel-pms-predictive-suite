import numpy as np
import pandas as pd
import pytest

from src.evaluation import pca_comparison as experiment
from src.preprocessing.pipelines import SOURCE_FEATURES


def sample(n=100):
    rng = np.random.default_rng(42)
    df = pd.DataFrame(0, index=range(n), columns=SOURCE_FEATURES)
    return df.assign(LeadTime=np.arange(n), ArrivalDateYear=2016, ArrivalDateMonth="May",
                     ArrivalDateDayOfMonth=rng.integers(1, 28, n), Adults=2,
                     StaysInWeekNights=rng.integers(1, 10, n), Agent="1", Company="NULL",
                     CustomerType="Transient", DistributionChannel="Direct", Meal="BB",
                     MarketSegment="Direct", ReservedRoomType="A", Country="EGY",
                     ADR=rng.normal(90, 10, n), IsCanceled=rng.integers(0, 2, n))


def test_overlap_rejected(tmp_path):
    data = sample()
    with pytest.raises(ValueError, match="Overlapping"):
        experiment.compare(data, data, tmp_path, tmp_path)


def test_comparison(monkeypatch, tmp_path):
    data = sample()
    train, valid = data.iloc[:80], data.iloc[80:].copy()
    valid["Country"] = "unseen"
    valid.loc[80, "ADR"] = np.nan
    def load(name):
        return {"train": train, "validation": valid}[name]

    monkeypatch.setattr(experiment, "load_partition", load)
    monkeypatch.setattr(experiment, "OUTPUT", tmp_path)
    monkeypatch.setattr(experiment, "ROOT", tmp_path)
    experiment.main()
    for task in ("regression", "classification"):
        results = pd.read_csv(tmp_path / f"{task}.csv").set_index("representation")
        variance = pd.read_csv(tmp_path / f"{task}_variance.csv")
        assert variance.cumulative.iloc[-1] >= 0.95
        assert (variance.cumulative.iloc[:-1] < 0.95).all()
        assert results.loc["pca", "dimensions"] == len(variance)
        assert (results.validation_rows == (19 if task == "regression" else 20)).all()
        if task == "classification":
            assert results.loc["lda", "dimensions"] == 1
    assert len(list((tmp_path / "artifacts").glob("*.joblib"))) == 5
