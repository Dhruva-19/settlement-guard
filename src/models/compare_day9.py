"""Day 9: LSTM vs XGBoost on the same open test trades (SYNTHETIC data).

Run from the project folder:  python -m src.models.compare_day9
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.models.capacity_day8 import daily_counts, gap_range


def load_both():
    """One row per test trade with both the XGBoost and the LSTM score."""
    xgb = pd.read_csv("reports/test_scores_t2100.csv")
    lstm = pd.read_csv("reports/lstm_scores_t2100.csv")
    table = pd.read_csv("data/processed/model_table_T_2100.csv")
    table = table[table["split"] == "test"].reset_index(drop=True)

    # the XGBoost file has no trade_id, so first prove the rows line up
    assert len(table) == len(xgb), "row counts differ"
    assert (table["trade_date"] == xgb["trade_date"]).all(), "dates differ"
    assert (table["target"] == xgb["failed"]).all(), "results differ"
    assert (table["snap_steps_open"] == xgb["open_steps"]).all(), "open steps differ"

    xgb["trade_id"] = table["trade_id"]
    both = xgb[xgb["open_steps"] > 0].merge(
        lstm[["trade_id", "lstm_mean"]], on="trade_id", how="left", validate="one_to_one"
    )
    assert both["lstm_mean"].notna().all(), "some open trades have no LSTM score"
    return both


def pr_auc_gap_range(data, n_draws=1000, seed=42):
    """95% range for (LSTM PR-AUC - XGBoost PR-AUC), re-drawing whole days."""
    rng = np.random.default_rng(seed)
    days = [group for _, group in data.groupby("trade_date")]
    gaps = []
    for _ in range(n_draws):
        picks = rng.integers(0, len(days), len(days))
        sample = pd.concat([days[i] for i in picks])
        lstm = average_precision_score(sample["failed"], sample["lstm_mean"])
        xgb = average_precision_score(sample["failed"], sample["model_score"])
        gaps.append(lstm - xgb)
    return np.percentile(gaps, 2.5), np.percentile(gaps, 97.5)


def main():
    data = load_both()
    print("SYNTHETIC data, open test trades:", len(data))
    print("XGBoost PR-AUC:", round(average_precision_score(data["failed"], data["model_score"]), 3))
    print("LSTM PR-AUC:   ", round(average_precision_score(data["failed"], data["lstm_mean"]), 3))
    low, high = pr_auc_gap_range(data)
    print("LSTM minus XGBoost PR-AUC, 95% range:", round(low, 3), "to", round(high, 3))

    rows = []
    for percent in [10, 20]:
        xgb_days = daily_counts(data, percent)
        lstm_days = daily_counts(data.assign(model_score=data["lstm_mean"]), percent)

        # gap_range computes "model minus rule", so put XGBoost in the rule column
        pair = lstm_days.assign(rule=xgb_days["model"])
        low, high = gap_range(pair)

        failures = xgb_days["failures"].sum()
        rows.append({
            "capacity_percent": percent,
            "rule_caught": xgb_days["rule"].sum() / failures,
            "xgboost_caught": xgb_days["model"].sum() / failures,
            "lstm_caught": lstm_days["model"].sum() / failures,
            "lstm_minus_xgb_low": low,
            "lstm_minus_xgb_high": high,
        })

    result = pd.DataFrame(rows).round(3)
    result.to_csv("reports/lstm_vs_xgboost_t2100.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
