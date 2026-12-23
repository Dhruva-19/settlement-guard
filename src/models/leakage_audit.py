"""
Settlement Guard - Leakage audit of the Day 6 snapshot results (SYNTHETIC data only)

Run from the project root (after snapshot_features):
    python -m src.models.leakage_audit

Question: is the high T+1 07:00 score real prediction, or are we just reading an answer
that is already (almost) certain?   We run 5 checks.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config as C
from src.features.build_features import BASE_FEATURES, HISTORY_FEATURES
from src.features.snapshot_features import SNAPSHOT_FEATURES, SNAPSHOTS

warnings.filterwarnings("ignore")
OUTCOME_COLUMNS = set(C.OUTCOME_COLUMNS) | {"target", "status", "fail_reason"}


def load_photo(name):
    file_name = "data/processed/model_table_" + name.replace(":", "").replace("+", "p") + ".csv"
    return pd.read_csv(file_name, parse_dates=["trade_date", "settlement_date", "snapshot_ts"])


def logistic_pr_auc(train, test, features):
    """Quick, simple model so the check is easy to understand."""
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(train[features], train["target"])
    return average_precision_score(test["target"], model.predict_proba(test[features])[:, 1])


def main():
    all_features = BASE_FEATURES + HISTORY_FEATURES + SNAPSHOT_FEATURES

    # ---------- Check 1 : no outcome column among the inputs ----------
    print("CHECK 1: outcome columns used as inputs:", sorted(set(all_features) & OUTCOME_COLUMNS) or "none")
    print("         inputs per photo time: the same", len(all_features), "columns; only their VALUES change.\n")

    # ---------- Check 2 : each input alone (a leak would show up as one feature that is far too good) ----------
    print("CHECK 2: best single input per photo time (TEST period, PR-AUC of that input alone)")
    for name in SNAPSHOTS:
        df = load_photo(name)
        test = df[df["split"] == "test"]
        scores = {}
        for f in all_features:
            a = average_precision_score(test["target"], test[f])
            b = average_precision_score(test["target"], -test[f])      # try both directions
            scores[f] = max(a, b)
        best = sorted(scores.items(), key=lambda x: -x[1])[:3]
        print(f"  {name:10s}", ", ".join(f"{f}={v:.3f}" for f, v in best))
    print()

    # ---------- Check 3 : ablation (remove input groups and watch the score) ----------
    print("CHECK 3: logistic PR-AUC on TEST with different input groups")
    rows = []
    for name in SNAPSHOTS:
        df = load_photo(name)
        train, test = df[df["split"] == "train"], df[df["split"] == "test"]
        rows.append({
            "photo": name,
            "base+history only (Day 5)": logistic_pr_auc(train, test, BASE_FEATURES + HISTORY_FEATURES),
            "only snap_steps_open": logistic_pr_auc(train, test, ["snap_steps_open"]),
            "all snapshot inputs": logistic_pr_auc(train, test, all_features),
        })
    print(pd.DataFrame(rows).round(3).to_string(index=False), "\n")

    # ---------- Check 4 : how "certain" is the 07:00 picture? ----------
    df = load_photo("T+1_07:00")
    open_trades = df[df["snap_any_open"] == 1]
    print("CHECK 4: T+1 07:00, fail rate of OPEN trades by number of open steps")
    print(open_trades.groupby("snap_steps_open")["target"].agg(trades="size", fail_rate="mean").round(3), "\n")
    print("         fail rate by which step is open (custodian is due in 30 minutes, others in 3.5 to 4 hours)")
    for col, label in [("snap_cust_done", "custodian"), ("snap_ssi_done", "SSI"),
                       ("snap_payin_done", "pay-in ready"), ("snap_alloc_done", "allocation")]:
        sub = open_trades[open_trades[col] == 0]
        print(f"  {label:13s} open: {len(sub):5d} trades, fail rate {sub['target'].mean():.3f}")
    print()

    # ---------- Check 5 : warning time left (lead time) for the trades that really fail ----------
    events = pd.read_csv("data/raw/trade_events.csv", parse_dates=["actual_ts", "deadline_ts"])
    bad = events[events["status"].isin(["DONE_LATE", "NEVER_COMPLETED"])]
    first_missed = bad.groupby("trade_id")["deadline_ts"].min().rename("first_missed_deadline")
    fails = df[df["target"] == 1].merge(first_missed, left_on="trade_id", right_index=True)
    lead_min = (fails["first_missed_deadline"] - fails["snapshot_ts"]).dt.total_seconds() / 60
    print("CHECK 5: warning time at 07:00 before the first deadline that is missed (failed trades only)")
    print(f"  median {lead_min.median():.0f} min | under 60 min: {(lead_min < 60).mean():.0%} | 3 hours or more: {(lead_min >= 180).mean():.0%}")
    print(f"  of all failed trades, {fails['snap_any_open'].mean():.0%} were still 'open' at 07:00 (the rest could not be caught)\n")

    # ---------- Check 6 : same trade or future data across the date split ----------
    full = pd.read_csv("data/processed/model_table.csv", parse_dates=["trade_date"])
    print("CHECK 6: duplicate trade ids:", int(full["trade_id"].duplicated().sum()))
    last = full.groupby("split")["trade_date"].max()
    first = full.groupby("split")["trade_date"].min()
    print(f"         train ends {last['train'].date()} < valid starts {first['valid'].date()};"
          f" valid ends {last['valid'].date()} < test starts {first['test'].date()}")


if __name__ == "__main__":
    main()
