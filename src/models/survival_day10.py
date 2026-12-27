"""Day 10: WHEN will an open step finish, and will it miss its deadline?

All data in this project is SYNTHETIC.

Idea (called "survival analysis"): after the 21:00 photo, look at the next
morning in half-hour slots. For every step that is still open, the model learns:
"it was still open before this slot - what is the chance it finishes in this slot?"
"""
import numpy as np
import pandas as pd
import xgboost as xgb

from src import config as C
from src.features.build_features import BASE_FEATURES, HISTORY_FEATURES
from src.features.snapshot_features import SNAPSHOT_FEATURES

# Each slot is named by its END time, in minutes after midnight of the settlement day.
# 06:00, 06:30, 07:00 ... 11:00. The first slot also covers the quiet night.
SLOTS = list(range(6 * 60, C.FUNDS_PAYIN_CUTOFF_MIN + 1, 30))

# step -> its deadline (from config.py)
DEADLINES = {
    "CUSTODIAN_CONFIRMED": C.CUSTODIAN_CONFIRM_CUTOFF_MIN,   # 07:30
    "SSI_MATCHED": C.SSI_CUTOFF_MIN,                         # 10:30 (our assumption)
    "SECURITIES_READY": C.SECURITIES_PAYIN_CUTOFF_MIN,       # 10:30
    "FUNDS_READY": C.FUNDS_PAYIN_CUTOFF_MIN,                 # 11:00
}

SLOT_FEATURES = ["step_is_custodian", "step_is_ssi", "step_is_securities", "step_is_funds",
                 "slot_minute", "minutes_left"]
FEATURES = BASE_FEATURES + HISTORY_FEATURES + SNAPSHOT_FEATURES + SLOT_FEATURES


def find_open_steps(trades, events):
    """One row for every deadline step that is NOT done at the photo time."""
    # when did each step finish?
    finish_time = {}
    for row in events.itertuples(index=False):
        finish_time[(row.trade_id, row.step)] = row.actual_ts

    rows = []
    for trade in trades.itertuples(index=False):
        steps = ["SSI_MATCHED"]
        if trade.requires_custodian == 1:
            steps.append("CUSTODIAN_CONFIRMED")
        if trade.side == "BUY":
            steps.append("FUNDS_READY")
        else:
            steps.append("SECURITIES_READY")

        for step in steps:
            done = finish_time.get((trade.trade_id, step), pd.NaT)
            if pd.notna(done) and done <= trade.snapshot_ts:
                continue                              # already done at 21:00, nothing to predict

            if pd.isna(done):
                done_minute = np.inf                  # never finished
            else:
                done_minute = (done - trade.settlement_date).total_seconds() / 60

            rows.append({
                "trade_id": trade.trade_id,
                "step": step,
                "deadline_minute": DEADLINES[step],
                "done_minute": done_minute,
                "missed": int(done_minute > DEADLINES[step]),
            })
    return pd.DataFrame(rows)


def make_slot_rows(open_steps, trades, for_training):
    """Turn each open step into one row per half-hour slot, up to its deadline.

    Training: stop after the slot where the step finishes (it is no longer open).
    Predicting: keep every slot, because we do not know when it will finish.
    """
    rows = []
    for item in open_steps.itertuples(index=False):
        for slot in SLOTS:
            if slot > item.deadline_minute:
                break
            finished_now = int(item.done_minute <= slot)
            rows.append((item.trade_id, item.step, slot, item.deadline_minute - slot, finished_now))
            if for_training and finished_now == 1:
                break

    slot_rows = pd.DataFrame(rows, columns=["trade_id", "step", "slot_minute",
                                            "minutes_left", "finished_now"])
    slot_rows["step_is_custodian"] = (slot_rows["step"] == "CUSTODIAN_CONFIRMED").astype(int)
    slot_rows["step_is_ssi"] = (slot_rows["step"] == "SSI_MATCHED").astype(int)
    slot_rows["step_is_securities"] = (slot_rows["step"] == "SECURITIES_READY").astype(int)
    slot_rows["step_is_funds"] = (slot_rows["step"] == "FUNDS_READY").astype(int)

    trade_columns = BASE_FEATURES + HISTORY_FEATURES + SNAPSHOT_FEATURES
    return slot_rows.merge(trades[["trade_id"] + trade_columns], on="trade_id", how="left")


def train_model(train_rows, valid_rows):
    """XGBoost that predicts: chance this open step finishes in this slot."""
    model = xgb.XGBClassifier(
        n_estimators=2000, learning_rate=0.03, max_depth=4, min_child_weight=10,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
        eval_metric="logloss", early_stopping_rounds=100, random_state=C.SEED)
    model.fit(train_rows[FEATURES], train_rows["finished_now"],
              eval_set=[(valid_rows[FEATURES], valid_rows["finished_now"])], verbose=False)
    return model


def add_still_open_chance(slot_rows, finish_chance):
    """Chance a step is STILL open after each slot = multiply (1 - finish chance) slot by slot."""
    result = slot_rows[["trade_id", "step", "slot_minute"]].copy()
    result["not_now"] = 1 - finish_chance
    result = result.sort_values(["trade_id", "step", "slot_minute"])
    result["still_open"] = result.groupby(["trade_id", "step"])["not_now"].cumprod()
    return result


def step_risks(curves, open_steps):
    """The risk of a step = chance it is still open at its own deadline (the last slot)."""
    last = curves.groupby(["trade_id", "step"], as_index=False)["still_open"].last()
    last = last.rename(columns={"still_open": "miss_chance"})
    return open_steps.merge(last, on=["trade_id", "step"])
