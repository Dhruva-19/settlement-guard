"""
Settlement Guard - Day 5 feature pipeline (SYNTHETIC data only)

Run from the project root:
    python -m src.features.build_features

PREDICTION TIME = market close (15:30) on the trade day. At that moment:
  - every trade of that day is known, so "how busy was today" is fair to use.
  - the result of an OLDER trade is known only AFTER its own pay-in cut-off has passed.

So when we calculate "how often did this client fail before?", we may only count
trades whose cut-off was already over by 15:30 today. If we counted later trades,
the model would see the future. That mistake is called LEAKAGE.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C

PRIOR_STRENGTH = 20      # ASSUMPTION: the overall fail rate counts as 20 "pretend past trades" for every client
RECENT_DAYS = 30         # ASSUMPTION: window for the "recent" fail rate


# ----------------------------------------------------------------------
# Step 1 : client history (leak-safe)
# ----------------------------------------------------------------------
def add_rolling_client_history(trades: pd.DataFrame) -> pd.DataFrame:
    """Adds 3 columns: client_past_trades, client_past_fail_rate, client_recent_fail_rate."""
    t = trades.copy()

    # when do we predict, and when does each trade's result become known?
    t["as_of_ts"] = t["trade_date"] + pd.to_timedelta(C.MARKET_CLOSE_MIN, unit="m")
    known_time = t["payin_cutoff_ts"].to_numpy()      # result is known at the pay-in cut-off
    as_of_time = t["as_of_ts"].to_numpy()
    failed = t["failed"].astype(int).to_numpy()

    # --- overall fail rate known at each prediction time ---
    # sort all trades by the time their result became known, then count with a running total
    order = np.argsort(known_time)
    sorted_known = known_time[order]
    running_fails = np.concatenate([[0], np.cumsum(failed[order])])
    # how many trades already had a known result at each prediction time?
    n_known = np.searchsorted(sorted_known, as_of_time, side="right")
    overall_rate = np.where(n_known > 0, running_fails[n_known] / np.maximum(n_known, 1), np.nan)
    overall_rate = pd.Series(overall_rate).fillna(0.03).to_numpy()   # 0.03 only for the very first trades

    # --- client by client ---
    n_past = np.zeros(len(t))
    rate_all = np.zeros(len(t))
    rate_recent = np.zeros(len(t))
    window = np.timedelta64(RECENT_DAYS, "D")

    for client, rows in t.groupby("client_id").indices.items():
        rows = np.asarray(rows)
        # this client's trades, sorted by when their result became known
        k = known_time[rows]
        o = np.argsort(k)
        k_sorted = k[o]
        fails_sorted = failed[rows][o]
        running = np.concatenate([[0], np.cumsum(fails_sorted)])

        a = as_of_time[rows]
        up_to_now = np.searchsorted(k_sorted, a, side="right")             # results known by prediction time
        before_window = np.searchsorted(k_sorted, a - window, side="right")  # results older than the window

        n_all = up_to_now
        fails_all = running[up_to_now]
        n_recent = up_to_now - before_window
        fails_recent = running[up_to_now] - running[before_window]

        # "smoothing": a client with 0 past trades gets the overall rate instead of 0 or 100%
        prior_fails = overall_rate[rows] * PRIOR_STRENGTH
        n_past[rows] = n_all
        rate_all[rows] = (fails_all + prior_fails) / (n_all + PRIOR_STRENGTH)
        rate_recent[rows] = (fails_recent + prior_fails) / (n_recent + PRIOR_STRENGTH)

    t["client_past_trades"] = n_past
    t["client_past_fail_rate"] = rate_all
    t["client_recent_fail_rate"] = rate_recent
    return t


# ----------------------------------------------------------------------
# Step 2 : split by date (never random)
# ----------------------------------------------------------------------
def time_split(trades: pd.DataFrame, train=0.6, valid=0.2):
    """First 60% of days = train, next 20% = valid, last 20% = test. Returns a Series of labels."""
    days = np.sort(trades["trade_date"].unique())
    n_days = len(days)
    last_train_day = days[int(n_days * train) - 1]
    last_valid_day = days[int(n_days * (train + valid)) - 1]
    split = np.where(trades["trade_date"] <= last_train_day, "train",
            np.where(trades["trade_date"] <= last_valid_day, "valid", "test"))
    return pd.Series(split, index=trades.index, name="split")


# ----------------------------------------------------------------------
# Step 3 : turn text columns into numbers
# ----------------------------------------------------------------------
def build_model_table(trades: pd.DataFrame) -> pd.DataFrame:
    t = add_rolling_client_history(trades)
    t["split"] = time_split(t)

    t["side_is_sell"] = (t["side"] == "SELL").astype(int)
    for col in ["requires_custodian", "is_amended", "ssi_on_file"]:
        t[col] = t[col].astype(int)                       # True/False -> 1/0
    t["log_notional"] = np.log1p(t["notional_inr"])       # log makes huge trade sizes easier for models
    t["target"] = t["failed"].astype(int)                 # what we want to predict

    t = pd.get_dummies(t, columns=["client_type"], prefix="ctype", dtype=int)   # one-hot encoding
    return t


# Inputs allowed in the model (all known by 15:30 on the trade day)
BASE_FEATURES = [
    "requires_custodian", "side_is_sell", "log_notional", "notional_vs_client_avg",
    "security_liquidity_tier", "is_amended", "ssi_on_file", "client_age_days",
    "exec_minute_of_day", "day_trade_count", "day_load_ratio", "calendar_gap_days",
    "minutes_exec_to_cutoff",
    "ctype_DOMESTIC_INSTITUTION", "ctype_FPI", "ctype_MUTUAL_FUND", "ctype_RETAIL",
]
HISTORY_FEATURES = ["client_past_trades", "client_past_fail_rate", "client_recent_fail_rate"]
OLD_PROXY = ["client_fail_rate_proxy"]     # Day 4 column, fixed per client. Used only in the ablation test.


def main():
    trades = pd.read_csv("data/raw/trades.csv",
                         parse_dates=["trade_date", "settlement_date", "execution_ts",
                                      "payin_cutoff_ts", "completion_ts"])
    table = build_model_table(trades)

    out_folder = Path("data/processed")
    out_folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_folder / "model_table.csv", index=False)

    print(table.groupby("split").agg(trades=("target", "size"), fail_rate=("target", "mean"),
                                     first_day=("trade_date", "min"), last_day=("trade_date", "max")))


if __name__ == "__main__":
    main()
