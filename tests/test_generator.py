"""Run from project root:  pytest -q"""
import pandas as pd
import pytest

from src import config as C
from src.data_gen.generate_trades import generate


@pytest.fixture(scope="module")
def data():
    return generate(n_trades=20_000, seed=C.SEED)


def test_everything_is_labelled_synthetic(data):
    trades, events = data
    assert (trades["data_source"] == "SYNTHETIC").all()
    assert (events["data_source"] == "SYNTHETIC").all()
    assert trades["trade_id"].str.startswith("SYN").all()


def test_same_seed_same_data():
    a, _ = generate(n_trades=2_000, seed=1)
    b, _ = generate(n_trades=2_000, seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_t_plus_1_and_no_weekends(data):
    trades, _ = data
    assert (trades["settlement_date"] > trades["trade_date"]).all()
    assert (trades["settlement_date"].dt.day_of_week < 5).all()
    assert (trades["trade_date"].dt.day_of_week < 5).all()


def test_fail_rate_is_sensible(data):
    trades, _ = data
    assert 0.02 <= trades["failed"].mean() <= 0.08


def test_failed_trades_have_a_reason_and_good_ones_do_not(data):
    trades, _ = data
    assert (trades.loc[trades["failed"], "fail_reason"] != "NONE").all()
    assert (trades.loc[~trades["failed"], "fail_reason"] == "NONE").all()


def test_failed_means_a_deadline_was_missed(data):
    trades, events = data
    bad = events[events["status"].isin(["DONE_LATE", "NEVER_COMPLETED"])]["trade_id"].unique()
    assert set(trades.loc[trades["failed"], "trade_id"]) == set(bad)


def test_custodian_step_only_for_custodial_clients(data):
    trades, events = data
    cust = events[events["step"] == "CUSTODIAN_CONFIRMED"].merge(trades, on="trade_id")
    assert cust["requires_custodian"].all()


def test_no_outcome_column_in_model_inputs():
    assert not set(C.EX_ANTE_COLUMNS) & set(C.OUTCOME_COLUMNS)


def test_ex_ante_columns_exist(data):
    trades, _ = data
    assert set(C.EX_ANTE_COLUMNS) <= set(trades.columns)
