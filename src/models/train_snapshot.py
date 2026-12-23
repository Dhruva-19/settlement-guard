"""
Settlement Guard - Day 6: does a "photo" of open steps help? (SYNTHETIC data only)

Run from the project root (after build_features and snapshot_features):
    python -m src.models.train_snapshot

For each photo time we score, on the TEST period:
  rule(steps_open)  a simple rule with NO learning: more open steps = riskier
  logistic / lightgbm / xgboost  trained on BASE + HISTORY + SNAPSHOT inputs
Two ways of scoring:
  ALL trades        same as Day 5
  OPEN-ONLY trades  only trades that still have an open step = the queue ops really review
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.features.build_features import BASE_FEATURES, HISTORY_FEATURES
from src.features.snapshot_features import SNAPSHOT_FEATURES, SNAPSHOTS
from src.models.train_baseline import evaluate, fit_models, predict

warnings.filterwarnings("ignore", message=".*eval_set.*")

FEATURES = BASE_FEATURES + HISTORY_FEATURES + SNAPSHOT_FEATURES


def open_only_report(part, score):
    """Score only the trades that still have an open step at photo time."""
    is_open = (part["snap_any_open"] == 1).to_numpy()
    y = part["target"].to_numpy()[is_open]
    s = np.asarray(score)[is_open]

    order = np.argsort(-s, kind="stable")                 # riskiest first
    top_20_percent = max(1, int(round(len(y) * 0.20)))
    return {"open_trades": int(is_open.sum()),
            "open_fail_rate": float(y.mean()),
            "open_pr_auc": average_precision_score(y, s),
            "open_precision@20%": float(y[order][:top_20_percent].mean())}


def main():
    rows = []
    for photo_name in SNAPSHOTS:
        # ---- Step 1 : load the table made for this photo time and cut it by date ----
        file_name = "data/processed/model_table_" + photo_name.replace(":", "").replace("+", "p") + ".csv"
        df = pd.read_csv(file_name, parse_dates=["trade_date"])
        train = df[df["split"] == "train"]
        valid = df[df["split"] == "valid"]
        test = df[df["split"] == "test"]

        # ---- Step 2 : the rule (no learning) and the 3 trained models ----
        scores = {"rule(steps_open)": test["snap_steps_open"].to_numpy() + 0.0}
        models = fit_models(train[FEATURES], train["target"], valid[FEATURES], valid["target"])
        for model_name, model in models.items():
            scores[model_name] = predict(model, test[FEATURES])

        # ---- Step 3 : score everything on the TEST period ----
        for model_name, score in scores.items():
            result = evaluate(test["target"], score)
            result.update(open_only_report(test, score))
            rows.append({"photo": photo_name, "model": model_name, **result})

    results = pd.DataFrame(rows)
    Path("reports").mkdir(exist_ok=True)
    results.to_csv("reports/day6_results.csv", index=False)

    cols = ["photo", "model", "pr_auc", "recall@5%", "open_trades", "open_fail_rate",
            "open_pr_auc", "open_precision@20%"]
    pd.set_option("display.width", 220)
    print("TEST period, SYNTHETIC data:")
    print(results[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
