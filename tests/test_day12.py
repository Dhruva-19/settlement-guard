"""Tests for the dashboard logic (tiny hand-made SYNTHETIC trades)."""
import pandas as pd

from src.dashboard.queue_view import build_queue

trades = pd.DataFrame({"trade_id": ["A", "B"], "side": ["BUY", "SELL"],
                       "notional_inr": [1000, 2000], "exec_minute_of_day": [600, 700],
                       "score": [0.5, 0.5]})
steps = pd.DataFrame({"trade_id": ["A", "B"], "step": ["FUNDS_READY", "CUSTODIAN_CONFIRMED"],
                      "deadline_minute": [660, 450], "done_minute": [900, 400]})


def test_nearer_deadline_comes_first():
    assert list(build_queue(trades, steps, 330)["Trade"]) == ["B", "A"]


def test_finished_trade_leaves_the_queue():
    assert list(build_queue(trades, steps, 420)["Trade"]) == ["A"]


def test_late_trade_leaves_the_queue():
    assert build_queue(trades, steps, 660).empty


def test_future_is_not_shown():
    assert not any("done" in c.lower() or "fail" in c.lower() for c in build_queue(trades, steps, 330))
