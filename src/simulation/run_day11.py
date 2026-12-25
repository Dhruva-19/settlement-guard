"""Day 11: our review order vs first-come-first-served (SYNTHETIC data).

Run from the project folder:  python -m src.simulation.run_day11
"""
import numpy as np
import pandas as pd

from src.features.build_features import BASE_FEATURES, HISTORY_FEATURES
from src.features.snapshot_features import SNAPSHOT_FEATURES
from src.models import survival_day10 as S
from src.models.train_baseline import fit_models, predict
from src.simulation import queue_sim_day11 as Q

FEATURES = BASE_FEATURES + HISTORY_FEATURES + SNAPSHOT_FEATURES
POLICIES = ["fcfs", "deadline_rule", "model", "model_time", "perfect"]


def build_days(part, events):
    """Turn a table of open trades into a list of days, each a list of trade dictionaries."""
    open_steps = S.find_open_steps(part, events)
    steps_of = {}
    for row in open_steps.itertuples(index=False):
        steps_of.setdefault(row.trade_id, []).append((row.deadline_minute, row.done_minute))

    days = []
    for _, group in part.groupby("settlement_date"):
        day = []
        for row in group.itertuples(index=False):
            if row.trade_id not in steps_of:
                continue        # only the allocation step was open: no deadline step to review
            day.append({"score": row.score, "exec": row.exec_minute_of_day,
                        "steps": steps_of[row.trade_id], "failed": int(row.target)})
        days.append(day)
    return days


def replay(days, policy, reviewers, review_minutes):
    """Run every morning. Returns one list of catch times per day."""
    return [Q.run_one_morning(day, policy, reviewers, review_minutes) for day in days]


def summarise(days, results):
    """One row of numbers per policy."""
    failures = sum(t["failed"] for day in days for t in day)
    rows = []
    for policy, catches in results.items():
        saved = [Q.minutes_saved(f, o) for f, o in zip(results["fcfs"], catches)]
        saved = [s for s in saved if s is not None]
        rows.append({"policy": policy,
                     "reached_in_time": sum(len(c) for c in catches) / failures,
                     "minutes_saved_vs_fcfs": np.mean(saved)})
    return pd.DataFrame(rows)


def gap_range(days, a, b, n_draws=1000, seed=42):
    """95% range for the share of failures reached by a minus b, re-drawing whole days."""
    rng = np.random.default_rng(seed)
    a_count = np.array([len(c) for c in a])
    b_count = np.array([len(c) for c in b])
    failures = np.array([sum(t["failed"] for t in day) for day in days])
    gaps = []
    for _ in range(n_draws):
        p = rng.integers(0, len(days), len(days))
        gaps.append((a_count[p].sum() - b_count[p].sum()) / failures[p].sum())
    return np.percentile(gaps, 2.5), np.percentile(gaps, 97.5)


def main():
    table = pd.read_csv("data/processed/model_table_T_2100.csv", parse_dates=["snapshot_ts", "settlement_date"])
    events = pd.read_csv("data/raw/trade_events.csv", parse_dates=["actual_ts"])

    train = table[table["split"] == "train"]
    valid = table[table["split"] == "valid"]
    model = fit_models(train[FEATURES], train["target"], valid[FEATURES], valid["target"])["xgboost"]
    table["score"] = predict(model, table[FEATURES])

    open_trades = table[table["snap_any_open"] == 1]
    valid_days = build_days(open_trades[open_trades["split"] == "valid"], events)
    test_days = build_days(open_trades[open_trades["split"] == "test"], events)
    print("SYNTHETIC data. Assumed: start 05:30,", Q.REVIEW_MINUTES, "minutes per review")

    # Step 1: choose between our two model orders on VALID (not on test)
    results = {p: replay(valid_days, p, 1, Q.REVIEW_MINUTES) for p in ["model", "model_time"]}
    counts = {p: sum(len(c) for c in r) for p, r in results.items()}
    chosen = max(counts, key=counts.get)
    print("VALID period failures reached:", counts, "-> our order:", chosen)

    # Step 2: test period, normal and busier days, 1 / 2 / 3 reviewers
    all_rows = []
    for load in [1, 1.5, 2]:
        for reviewers in [1, 2, 3]:
            parts = []
            seeds = [42] if load == 1 else [1, 2, 3, 4, 5]     # average 5 random busy versions
            for seed in seeds:
                days = Q.make_busier(test_days, load, seed)
                results = {p: replay(days, p, reviewers, Q.REVIEW_MINUTES) for p in POLICIES}
                parts.append(summarise(days, results))
            row = pd.concat(parts).groupby("policy", sort=False).mean().reset_index()
            row.insert(0, "reviewers", reviewers)
            row.insert(0, "load", load)
            all_rows.append(row)
    out = pd.concat(all_rows).round(3)
    out["data_source"] = "SYNTHETIC"
    out.to_csv("reports/simulation_day11.csv", index=False)
    print(out.drop(columns="data_source").to_string(index=False))

    # Step 3: is the win real, or luck? (normal load, 1 reviewer)
    results = {p: replay(test_days, p, 1, Q.REVIEW_MINUTES) for p in POLICIES}
    for other in ["fcfs", "deadline_rule"]:
        low, high = gap_range(test_days, results[chosen], results[other])
        print(f"{chosen} minus {other}: 95% range {low:+.1%} to {high:+.1%}")

    # Step 4: our 15 minutes is a guess, so try other review lengths (normal load, 1 reviewer)
    print("\nShare of failures reached in time, by review length")
    for minutes in [5, 10, 15, 20, 30]:
        line = [f"{minutes:>2} min:"]
        for p in ["fcfs", "deadline_rule", chosen]:
            row = summarise(test_days, {"fcfs": replay(test_days, "fcfs", 1, minutes),
                                        p: replay(test_days, p, 1, minutes)})
            share = row.loc[row["policy"] == p, "reached_in_time"].iloc[0]
            line.append(f"{p} {share:.1%}")
        print("  ".join(line))


if __name__ == "__main__":
    main()
