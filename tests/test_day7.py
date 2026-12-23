import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.models.bootstrap_day7 import bootstrap_pr_auc, compare_two
from src.models.shap_explain import get_shap_values, importance_table, reasons_for_one_trade


def make_fake_data():
    rng = np.random.default_rng(0)
    n = 2000
    X = pd.DataFrame({"open_steps": rng.integers(0, 5, n),
                      "notional": rng.random(n),
                      "noise": rng.random(n)})
    chance = 1 / (1 + np.exp(-(1.5 * X["open_steps"] - 4)))
    y = (rng.random(n) < chance).astype(int)
    return X, y


def test_range_contains_the_point_score():
    X, y = make_fake_data()
    table, _ = bootstrap_pr_auc(y, {"rule": X["open_steps"].values}, how_many=200)
    row = table[0]
    assert row["low_95"] <= row["pr_auc"] <= row["high_95"]


def test_same_seed_gives_same_result():
    X, y = make_fake_data()
    a, _ = bootstrap_pr_auc(y, {"r": X["open_steps"].values}, how_many=100, seed=1)
    b, _ = bootstrap_pr_auc(y, {"r": X["open_steps"].values}, how_many=100, seed=1)
    assert a == b


def test_real_signal_beats_noise():
    X, y = make_fake_data()
    scores = {"signal": X["open_steps"].values, "noise": X["noise"].values}
    _, all_scores = bootstrap_pr_auc(y, scores, how_many=200)
    result = compare_two(all_scores, "signal", "noise")
    assert result["gap_is_real"] is True


def test_redraw_by_day_runs():
    X, y = make_fake_data()
    days = np.arange(len(y)) // 20
    table, _ = bootstrap_pr_auc(y, {"r": X["open_steps"].values}, how_many=50, trade_days=days)
    assert len(table) == 1


def test_shap_finds_open_steps_first():
    X, y = make_fake_data()
    model = XGBClassifier(n_estimators=50, max_depth=3, verbosity=0)
    model.fit(X, y)
    X_used, values = get_shap_values(model, X)
    table = importance_table(X_used, values)
    assert table.loc[0, "feature"] == "open_steps"
    assert values.shape == X_used.shape
    assert len(reasons_for_one_trade(X_used, values, 0, how_many=2)) == 2