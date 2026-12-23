import numpy as np
import pandas as pd

from src.models.capacity_day8 import review_slots, caught_in_one_day, daily_counts


def test_slots_round_up():
    assert review_slots(30, 10) == 3
    assert review_slots(31, 10) == 4


def test_top_scores_are_reviewed_first():
    scores = np.array([0.9, 0.8, 0.1])
    failed = np.array([1, 0, 1])
    assert caught_in_one_day(scores, failed, 1) == 1


def test_ties_give_average_result():
    scores = np.array([2, 2, 2, 2])
    failed = np.array([1, 0, 0, 0])
    assert caught_in_one_day(scores, failed, 2) == 0.5


def test_finished_trades_are_ignored():
    data = pd.DataFrame({
        "trade_date": ["d1", "d1"], "failed": [1, 0],
        "model_score": [0.9, 0.1], "open_steps": [2, 0],
    })
    assert daily_counts(data, 100)["open"].iloc[0] == 1
