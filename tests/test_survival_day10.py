"""Day 10 checks on tiny hand-made examples (SYNTHETIC data)."""
import numpy as np
import pandas as pd

from src.models import survival_day10 as S

DAY = pd.Timestamp("2025-01-07")


def tiny_open_steps():
    trades = pd.DataFrame([{"trade_id": "A", "requires_custodian": 0, "side": "BUY",
                            "snapshot_ts": pd.Timestamp("2025-01-06 21:00"), "settlement_date": DAY}])
    events = pd.DataFrame([
        {"trade_id": "A", "step": "SSI_MATCHED", "actual_ts": pd.Timestamp("2025-01-06 20:00")},
        {"trade_id": "A", "step": "FUNDS_READY", "actual_ts": DAY + pd.Timedelta(hours=10, minutes=31)},
    ])
    return S.find_open_steps(trades, events)


def test_done_steps_are_skipped_and_late_step_is_missed():
    open_steps = tiny_open_steps()
    assert list(open_steps["step"]) == ["FUNDS_READY"]      # SSI was done before 21:00
    assert open_steps["missed"].iloc[0] == 1                # 11:01 is after the 11:00 deadline


def test_never_finished_step_is_missed():
    trades = pd.DataFrame([{"trade_id": "B", "requires_custodian": 1, "side": "SELL",
                            "snapshot_ts": pd.Timestamp("2025-01-06 21:00"), "settlement_date": DAY}])
    events = pd.DataFrame(columns=["trade_id", "step", "actual_ts"])
    open_steps = S.find_open_steps(trades, events)
    assert len(open_steps) == 3
    assert np.isinf(open_steps["done_minute"]).all()
    assert (open_steps["missed"] == 1).all()


def test_still_open_chance_multiplies_slot_by_slot():
    rows = pd.DataFrame({"trade_id": ["A", "A"], "step": ["FUNDS_READY"] * 2, "slot_minute": [360, 390]})
    curves = S.add_still_open_chance(rows, np.array([0.5, 0.2]))
    assert np.allclose(curves["still_open"], [0.5, 0.4])


def test_result_columns_are_not_model_inputs():
    for column in ["failed", "target", "done_minute", "missed", "finished_now", "minutes_late"]:
        assert column not in S.FEATURES
