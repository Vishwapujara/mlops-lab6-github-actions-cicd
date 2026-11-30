import numpy as np
import pytest

from spam import data
from spam.evaluate import expected_calibration_error, metrics


@pytest.fixture(scope="module")
def df():
    return data.load("data/spambase.csv")


def test_dataset_shape_and_dedup(df):
    assert df.shape == (4210, 58)          # 4,601 rows minus 391 exact duplicates
    assert not df.duplicated().any()
    assert set(df[data.TARGET].unique()) == {0, 1}


def test_split_is_disjoint_stratified_and_reproducible(df):
    train, calib, test = data.split(df, 0.2, 0.25, seed=42)
    assert len(train) + len(calib) + len(test) == len(df)
    assert set(train.index).isdisjoint(calib.index) and set(train.index).isdisjoint(test.index)
    rates = [part[data.TARGET].mean() for part in (train, calib, test)]
    assert np.ptp(rates) < 0.01
    again = data.split(df, 0.2, 0.25, seed=42)[2]
    assert test.index.equals(again.index)


def test_ece_is_zero_when_probabilities_match_outcomes():
    y = np.array([0] * 80 + [1] * 20)
    proba = np.full(100, 0.2)               # 20% predicted, 20% observed
    assert expected_calibration_error(y, proba) == pytest.approx(0)
    assert expected_calibration_error(y, np.full(100, 0.9)) == pytest.approx(0.7)


def test_metrics_perfect_model():
    y = np.array([0, 0, 1, 1])
    m = metrics(y, np.array([0.0, 0.1, 0.9, 1.0]))
    assert m["accuracy"] == m["f1"] == m["roc_auc"] == 1.0
    assert m["brier"] == pytest.approx(0.005)
