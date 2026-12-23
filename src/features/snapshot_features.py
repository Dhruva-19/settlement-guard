"""
Settlement Guard - Day 6 snapshot features (SYNTHETIC data only)

Run from the project root:
    python -m src.features.snapshot_features

IDEA: take a "photo" of every trade at one moment BEFORE the first deadline.
Real ops teams look at their screen and ask: "Which trades are still stuck?"
A photo may use ONLY events that happened before the photo time.
Anything after the photo time is the future and must stay hidden (otherwise = leakage).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C

# ASSUMPTION: these photo times are OUR choice, not market rules.
# name -> (which day, minutes after midnight of that day)
#   "trade"      = the trade day T
#   "settlement" = the settlement day (T+1, or Monday if T is Friday)
SNAPSHOTS = {
    "T_16:00":   ("trade", 16 * 60),        # just after market close
    "T_21:00":   ("trade", 21 * 60),        # last chance before ops go quiet
    "T+1_07:00": ("settlement", 7 * 60),    # morning screen check
}

# The earliest deadline of the whole process (custodian confirmation at 07:30 on T+1)
FIRST_DEADLINE_MIN = C.CUSTODIAN_CONFIRM_CUTOFF_MIN

PAYIN_STEPS = ["FUNDS_READY", "SECURITIES_READY"]    # buyer = funds, seller = securities

SNAPSHOT_FEATURES = [
    "snap_alloc_done", "snap_ssi_done", "snap_cust_done", "snap_payin_done",
    "snap_steps_open", "snap_any_open",
    "snap_min_to_cust_cutoff", "snap_min_to_payin_cutoff",
    "snap_min_since_alloc", "snap_alloc_delay_min",
    "snap_open_trades_same_day",
]


def add_snapshot_features(trades, events, anchor="settlement", snapshot_min=7 * 60):
    """Returns trades + snapshot columns. Uses ONLY events that finished at or before the photo time."""
    t = trades.copy()

    # ---- Step 1 : the photo time of every trade ----
    base_day = t["trade_date"] if anchor == "trade" else t["settlement_date"]
    t["snapshot_ts"] = base_day + pd.to_timedelta(snapshot_min, unit="m")

    # SAFETY GUARD: after a deadline has passed, "not done" already means "failed".
    # A photo taken then would just read the answer, so we refuse it.
    first_deadline = t["settlement_date"] + pd.to_timedelta(FIRST_DEADLINE_MIN, unit="m")
    if (t["snapshot_ts"] >= first_deadline).any():
        raise ValueError("Snapshot is at or after the first deadline: this would leak the label.")

    # ---- Step 2 : when did each step finish? (one row per trade, one column per step) ----
    ev = events.copy()
    ev["step_name"] = ev["step"].where(~ev["step"].isin(PAYIN_STEPS), "PAYIN_READY")
    finished_at = ev.pivot_table(index="trade_id", columns="step_name", values="actual_ts", aggfunc="first")
    finished_at = finished_at.reindex(t["trade_id"])          # same row order as trades
    photo_time = t["snapshot_ts"].to_numpy()

    def done_before_photo(step):
        """True only if the step finished at or before the photo time."""
        if step not in finished_at.columns:
            return np.zeros(len(t), dtype=bool)
        times = pd.to_datetime(finished_at[step]).to_numpy()
        return (~pd.isna(times)) & (times <= photo_time)      # NaT (never finished) -> False

    alloc_done = done_before_photo("ALLOCATION_CONFIRMED")
    ssi_done = done_before_photo("SSI_MATCHED")
    cust_done = done_before_photo("CUSTODIAN_CONFIRMED")
    payin_done = done_before_photo("PAYIN_READY")
    needs_custodian = t["requires_custodian"].astype(bool).to_numpy()

    # ---- Step 3 : done / not done flags ----
    t["snap_alloc_done"] = alloc_done.astype(int)
    t["snap_ssi_done"] = ssi_done.astype(int)
    # retail clients have no custodian step, so we count it as "done" (it can never be a problem)
    t["snap_cust_done"] = np.where(needs_custodian, cust_done, True).astype(int)
    t["snap_payin_done"] = payin_done.astype(int)
    done_count = t["snap_alloc_done"] + t["snap_ssi_done"] + t["snap_cust_done"] + t["snap_payin_done"]
    t["snap_steps_open"] = 4 - done_count
    t["snap_any_open"] = (t["snap_steps_open"] > 0).astype(int)

    # ---- Step 4 : time left (minutes) from the photo to each deadline. Deadlines are RULES, known in advance. ----
    custodian_deadline = t["settlement_date"] + pd.to_timedelta(C.CUSTODIAN_CONFIRM_CUTOFF_MIN, unit="m")
    payin_minute = np.where(t["side"] == "BUY", C.FUNDS_PAYIN_CUTOFF_MIN, C.SECURITIES_PAYIN_CUTOFF_MIN)
    payin_deadline = t["settlement_date"] + pd.to_timedelta(payin_minute, unit="m")
    one_minute = pd.Timedelta(minutes=1)
    t["snap_min_to_cust_cutoff"] = np.where(
        needs_custodian, (custodian_deadline - t["snapshot_ts"]) / one_minute, 9999)   # 9999 = no custodian step
    t["snap_min_to_payin_cutoff"] = (payin_deadline - t["snapshot_ts"]) / one_minute

    # ---- Step 5 : how fast was allocation? (-1 means allocation was not done at photo time) ----
    alloc_time = pd.to_datetime(finished_at["ALLOCATION_CONFIRMED"]).to_numpy()
    minutes_since_alloc = (t["snapshot_ts"].to_numpy() - alloc_time) / np.timedelta64(1, "m")
    t["snap_min_since_alloc"] = np.where(alloc_done, minutes_since_alloc, -1.0)

    minutes_exec_to_alloc = (alloc_time - t["execution_ts"].to_numpy()) / np.timedelta64(1, "m")
    t["snap_alloc_delay_min"] = np.where(alloc_done, minutes_exec_to_alloc, -1.0)

    # ---- Step 6 : ops workload = how many trades of the same settlement day still have an open step ----
    t["snap_open_trades_same_day"] = t.groupby("settlement_date")["snap_any_open"].transform("sum")
    return t


def main():
    table = pd.read_csv("data/processed/model_table.csv",
                        parse_dates=["trade_date", "settlement_date", "execution_ts"])
    events = pd.read_csv("data/raw/trade_events.csv", parse_dates=["actual_ts", "deadline_ts"])

    for name, (anchor, minute) in SNAPSHOTS.items():
        out = add_snapshot_features(table, events, anchor, minute)
        file_name = "data/processed/model_table_" + name.replace(":", "").replace("+", "p") + ".csv"
        out.to_csv(file_name, index=False)
        print(f"\n== photo at {name} (SYNTHETIC data) -> {file_name}")
        print(out.groupby("snap_any_open")["target"].agg(trades="size", fail_rate="mean").round(4))


if __name__ == "__main__":
    main()
