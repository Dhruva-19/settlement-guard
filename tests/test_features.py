"""Day 5 tests: leakage safety of features and the time split. SYNTHETIC data."""
import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.data_gen.generate_trades import generate
from src.features import build_features as F


@pytest.fixture(scope="module")
def trades():
    t, _ = generate(n_trades=6000, seed=7)
    return t


def test_history_uses_only_outcomes_known_by_close(trades):
    t = F.add_rolling_client_history(trades)
    rng = np.random.default_rng(0)
    for i in rng.choice(len(t), 25, replace=False):
        row = t.iloc[i]
        past = t[(t["client_id"] == row["client_id"]) & (t["payin_cutoff_ts"] <= row["as_of_ts"])]
        assert row["client_past_trades"] == len(past)


def test_changing_future_outcomes_does_not_change_features(trades):
    base = F.add_rolling_client_history(trades)
    cut = trades["trade_date"].quantile(0.5)
    changed = trades.copy()
    late = changed["trade_date"] > cut + pd.Timedelta(days=3)
    changed.loc[late, "failed"] = ~changed.loc[late, "failed"]       # flip the future
    new = F.add_rolling_client_history(changed)
    early = trades["trade_date"] <= cut
    cols = ["client_past_trades", "client_past_fail_rate", "client_recent_fail_rate"]
    pd.testing.assert_frame_equal(base.loc[early, cols], new.loc[early, cols])


def test_trade_does_not_count_itself(trades):
    t = F.add_rolling_client_history(trades)
    assert (t["payin_cutoff_ts"] > t["as_of_ts"]).all()   # own cut-off is after prediction time


def test_split_is_by_time_without_overlap(trades):
    s = F.time_split(trades)
    d = trades.assign(split=s)
    assert d[d.split == "train"]["trade_date"].max() < d[d.split == "valid"]["trade_date"].min()
    assert d[d.split == "valid"]["trade_date"].max() < d[d.split == "test"]["trade_date"].min()


def test_no_outcome_columns_in_features():
    feats = set(F.BASE_FEATURES + F.HISTORY_FEATURES)
    assert not feats & set(C.OUTCOME_COLUMNS)
    assert "target" not in feats and "fail_reason" not in feats
