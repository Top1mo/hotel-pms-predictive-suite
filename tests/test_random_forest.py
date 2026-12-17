import json

import pandas as pd
import pytest

from src.regression import random_forest as rf
from src.preprocessing.pipelines import SOURCE_FEATURES


def bookings(offset):
    rows = []
    for i in range(18):
        row = dict.fromkeys(SOURCE_FEATURES, 0)
        row.update(ArrivalDateYear=2016, ArrivalDateMonth="May", ArrivalDateDayOfMonth=10,
                   LeadTime=i+offset, Adults=2, StaysInWeekNights=3, Agent="1", Company="NULL",
                   CustomerType="Transient", ReservedRoomType="A", DistributionChannel="Direct",
                   MarketSegment="Direct", Meal="BB", Country="EGY", ADR=80+i, IsCanceled=i%2)
        rows.append(row)
    return pd.DataFrame(rows)


def test_group_overlap():
    with pytest.raises(ValueError, match="overlap"):
        rf.check_groups(bookings(0), bookings(5))


def test_workflow(monkeypatch, tmp_path):
    reads = []

    def load(name):
        reads.append(name)
        return bookings({"train": 0, "validation": 30, "test": 60}[name])

    monkeypatch.setattr(rf, "load_partition", load)
    monkeypatch.setattr(rf, "OUTPUT", tmp_path)
    monkeypatch.setattr(rf, "MODEL", tmp_path / "forest.joblib")
    monkeypatch.setattr(rf, "GRID", {"model__n_estimators": [3], "model__max_depth": [2, 4]})
    rf.tune(1)
    assert reads == ["train", "validation"]
    scores = json.loads((tmp_path / "selection.json").read_text())["validation"]
    assert set(scores) == {"baseline", "tuned"}
    assert set(scores["baseline"]) == {"RMSE", "MAE", "R2"}
    model = rf.joblib.load(rf.MODEL)
    X, _ = rf.task_data(bookings(0), "regression")
    assert list(X.columns) == SOURCE_FEATURES
    assert len(model.predict(X)) == len(X)
    columns = model.named_steps["preprocess"].named_steps["columns"]
    assert not {"ADR", "IsCanceled"}.intersection(columns.feature_names_in_)
    rf.finalize(1)
    rf.finalize(1)
    assert reads.count("test") == 1
    with pytest.raises(RuntimeError):
        rf.tune(1)

