"""Day 8: if ops can review only some trades, how many failures do we catch?

All data in this project is SYNTHETIC.

Needed columns: trade_date, failed (1/0), model_score, open_steps
"""
import numpy as np
import pandas as pd


def review_slots(n_trades, percent):
    """How many trades ops can review in one day (rounded up)."""
    return (n_trades * percent + 99) // 100


def caught_in_one_day(scores, failed, slots):
    """Failures caught if we review the `slots` highest scores.

    Many trades can have the same score (a tie). If only some of a tied
    group fit, we count the average result of picking them at random.
    """
    caught = 0.0
    left = slots
    for score in sorted(set(scores), reverse=True):
        group = failed[scores == score]
        take = min(left, len(group))
        caught += take * group.mean()
        left -= take
        if left == 0:
            break
    return caught


def daily_counts(data, percent):
    """One row per trade day: slots, failures, and failures caught."""
    open_trades = data[data["open_steps"] > 0]  # only trades still open
    rows = []
    for day, group in open_trades.groupby("trade_date"):
        failed = group["failed"].to_numpy().astype(int)
        slots = review_slots(len(group), percent)
        rows.append({
            "trade_date": day,
            "open": len(group),
            "slots": slots,
            "failures": failed.sum(),
            "model": caught_in_one_day(group["model_score"].to_numpy(), failed, slots),
            "rule": caught_in_one_day(group["open_steps"].to_numpy(), failed, slots),
            "perfect": min(slots, failed.sum()),  # best anyone could do
        })
    return pd.DataFrame(rows)


def summarise(days):
    """Turn daily rows into the numbers we report."""
    failures = days["failures"].sum()
    slots = days["slots"].sum()
    result = {
        "reviews_per_day": slots / len(days),
        "random_caught": (days["failures"] * days["slots"] / days["open"]).sum() / failures,
    }
    for name in ["rule", "model", "perfect"]:
        result[name + "_caught"] = days[name].sum() / failures  # recall
        result[name + "_useful"] = days[name].sum() / slots     # precision
    return result


def gap_range(days, n_draws=1000, seed=42):
    """95% range for (model caught - rule caught), re-drawing whole days."""
    rng = np.random.default_rng(seed)
    gaps = []
    for _ in range(n_draws):
        picks = rng.integers(0, len(days), len(days))
        sample = days.iloc[picks]
        gaps.append((sample["model"].sum() - sample["rule"].sum()) / sample["failures"].sum())
    return np.percentile(gaps, 2.5), np.percentile(gaps, 97.5)
