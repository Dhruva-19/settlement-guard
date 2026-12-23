"""Day 6 tests: snapshot features must not peek into the future (SYNTHETIC data). Run: pytest -q"""
import numpy as np
import pandas as pd
import pytest

from src.data_gen.generate_trades import generate
from src.features import snapshot_features as S


@pytest.fixture(scope="module")
def data():
    return generate(n_trades=6000, seed=7)


def test_photo_after_first_deadline_is_refused(data):
    trades, events = data
    with pytest.raises(ValueError):
        S.add_snapshot_features(trades, events, "settlement", 8 * 60)      # 08:00 is after 07:30


def test_events_after_the_photo_do_not_change_features(data):
    trades, events = data
    base = S.add_snapshot_features(trades, events, "settlement", 7 * 60)
    # Idea of the test: move every event that happens AFTER the photo 3 days later.
    # If the features do not change, the code never looked at the future.
    snap = trades.set_index("trade_id")["settlement_date"] + pd.Timedelta(minutes=7 * 60)
    later = events["actual_ts"] > events["trade_id"].map(snap)
    changed = events.copy()
    changed.loc[later, "actual_ts"] = changed.loc[later, "actual_ts"] + pd.Timedelta(days=3)
    again = S.add_snapshot_features(trades, changed, "settlement", 7 * 60)
    for col in S.SNAPSHOT_FEATURES:
        pd.testing.assert_series_equal(base[col], again[col], check_names=False)


def test_nothing_open_means_no_failure(data):
    """In our synthetic world, a trade with every step done before the first deadline cannot fail."""
    trades, events = data
    out = S.add_snapshot_features(trades, events, "settlement", 7 * 60)
    assert out.loc[out["snap_any_open"] == 0, "failed"].sum() == 0


def test_earlier_photo_has_more_open_trades(data):
    trades, events = data
    a = S.add_snapshot_features(trades, events, "trade", 16 * 60)["snap_any_open"].sum()
    b = S.add_snapshot_features(trades, events, "trade", 21 * 60)["snap_any_open"].sum()
    c = S.add_snapshot_features(trades, events, "settlement", 7 * 60)["snap_any_open"].sum()
    assert a > b > c


def test_no_outcome_columns_among_snapshot_features():
    banned = {"failed", "fail_reason", "completion_ts", "minutes_late", "status", "target"}
    assert not banned & set(S.SNAPSHOT_FEATURES)
