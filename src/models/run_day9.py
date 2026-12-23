"""Day 9: train the LSTM on the T 21:00 photo and save its test scores.

All data in this project is SYNTHETIC.
Run from the project folder:  python -m src.models.run_day9
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.models.lstm_day9 import predict, train_lstm

# Trade facts already known at 21:00. No result columns (failed, minutes_late...).
STATIC_COLUMNS = [
    "requires_custodian", "security_liquidity_tier", "side_is_sell",
    "log_notional", "notional_vs_client_avg", "is_amended", "ssi_on_file",
    "client_age_days", "exec_minute_of_day", "day_load_ratio",
    "calendar_gap_days", "minutes_exec_to_cutoff", "client_past_trades",
    "client_past_fail_rate", "client_recent_fail_rate",
    "ctype_DOMESTIC_INSTITUTION", "ctype_FPI", "ctype_MUTUAL_FUND",
    "ctype_RETAIL", "snap_min_to_cust_cutoff", "snap_min_to_payin_cutoff",
    "snap_open_trades_same_day",
]


def hours_between(later, earlier):
    return (later - earlier).total_seconds() / 3600


def build_sequences(trades, events, step_names):
    """Make one small table of events for each trade, oldest event first."""
    # keep only the events of these trades that have happened
    events = events[events["trade_id"].isin(trades["trade_id"])]
    events = events.dropna(subset=["actual_ts"]).sort_values("actual_ts", kind="stable")

    events_of_trade = {}
    for row in events.itertuples(index=False):
        events_of_trade.setdefault(row.trade_id, []).append(row)

    # one column per step name, plus 4 time columns
    width = len(step_names) + 4
    sequences = np.zeros((len(trades), len(step_names), width), dtype=np.float32)
    lengths = np.ones(len(trades), dtype=np.int64)

    for i, trade in enumerate(trades.itertuples(index=False)):
        position = 0
        start_time = None
        previous_time = None

        for event in events_of_trade.get(trade.trade_id, []):
            # THE LEAKAGE GUARD: nothing after the photo time
            if event.actual_ts > trade.snapshot_ts:
                break
            if start_time is None:
                start_time = event.actual_ts
                previous_time = event.actual_ts

            sequences[i, position, step_names.index(event.step)] = 1
            extra = len(step_names)
            sequences[i, position, extra] = hours_between(event.actual_ts, start_time) / 24
            sequences[i, position, extra + 1] = hours_between(event.actual_ts, previous_time) / 24
            if pd.notna(event.deadline_ts):
                sequences[i, position, extra + 2] = hours_between(event.deadline_ts, event.actual_ts) / 24
                sequences[i, position, extra + 3] = 1

            previous_time = event.actual_ts
            position = position + 1

        lengths[i] = max(position, 1)

    return sequences, lengths


def prepare_static(table):
    values = table[STATIC_COLUMNS].astype(float)
    # 9999 means "no custodian needed"; requires_custodian already says that
    values = values.replace(9999, 0)
    return values.fillna(0)


def main():
    trades = pd.read_csv("data/processed/model_table_T_2100.csv", parse_dates=["snapshot_ts"])
    events = pd.read_csv("data/raw/trade_events.csv", parse_dates=["deadline_ts", "actual_ts"])
    step_names = sorted(events["step"].unique())
    print("Steps:", step_names)

    open_trades = trades[trades["snap_any_open"] == 1]
    parts = {}
    for name in ["train", "valid", "test"]:
        parts[name] = open_trades[open_trades["split"] == name].reset_index(drop=True)
        print(name, "open trades:", len(parts[name]), "failures:", int(parts[name]["target"].sum()))

    # scaling numbers come from TRAINING trades only
    train_static = prepare_static(parts["train"])
    mean = train_static.mean()
    spread = train_static.std().replace(0, 1)

    data = {}
    for name, part in parts.items():
        sequences, lengths = build_sequences(part, events, step_names)
        static = ((prepare_static(part) - mean) / spread).to_numpy(dtype=np.float32)
        labels = part["target"].to_numpy(dtype=np.float32)
        data[name] = (sequences, lengths, static, labels)

    result = parts["test"][["trade_id", "trade_date", "target"]].copy()
    seed_columns = []
    for seed in [42, 7, 123]:
        model = train_lstm(data["train"], data["valid"], seed=seed)
        test = data["test"]
        column = "lstm_seed" + str(seed)
        result[column] = predict(model, test[0], test[1], test[2])
        seed_columns.append(column)
        print("seed", seed, "test PR-AUC:", round(average_precision_score(result["target"], result[column]), 3))

    result["lstm_mean"] = result[seed_columns].mean(axis=1)
    print("3-seed average PR-AUC:", round(average_precision_score(result["target"], result["lstm_mean"]), 3))

    Path("reports").mkdir(exist_ok=True)
    result.to_csv("reports/lstm_scores_t2100.csv", index=False)
    print("Saved reports/lstm_scores_t2100.csv (SYNTHETIC data)")


if __name__ == "__main__":
    main()
