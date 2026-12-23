"""Day 7 runner: bootstrap ranges + SHAP for the T 21:00 photo.
ALL DATA IS SYNTHETIC.

Self-check on stand-in data :  python -m src.models.run_day7 --demo
Real (synthetic) project data:  python -m src.models.run_day7
"""
import os
import sys
import numpy as np
import pandas as pd

from src.models.bootstrap_day7 import bootstrap_pr_auc, compare_two
from src.models.shap_explain import (get_shap_values, importance_table, top_share,
                                     reasons_for_one_trade, save_bar_chart)


def load_real_inputs():
    """Rebuild the T 21:00 model the same way Day 6 did (train_snapshot.py).
    Returns: model, X_test, y_test, rule_score, trade_days"""
    # imported here, so the --demo run does not need your data files
    from src.features.build_features import BASE_FEATURES, HISTORY_FEATURES
    from src.features.snapshot_features import SNAPSHOT_FEATURES, SNAPSHOTS
    from src.models.train_baseline import fit_models

    features = BASE_FEATURES + HISTORY_FEATURES + SNAPSHOT_FEATURES

    # Step 1: find the photo name that contains "21:00"
    photo_name = None
    for name in SNAPSHOTS:
        if "21:00" in name:
            photo_name = name
    if photo_name is None:
        raise ValueError("No 21:00 photo found. SNAPSHOTS has: " + str(list(SNAPSHOTS)))
    print("Using photo:", photo_name)

    # Step 2: load the table for this photo and cut it by date (same as Day 6)
    file_name = "data/processed/model_table_" + photo_name.replace(":", "").replace("+", "p") + ".csv"
    df = pd.read_csv(file_name, parse_dates=["trade_date"])
    train = df[df["split"] == "train"]
    valid = df[df["split"] == "valid"]
    test = df[df["split"] == "test"]

    # Step 3: train the models (same function as Day 6)
    models = fit_models(train[features], train["target"], valid[features], valid["target"])
    print("Models found:", list(models.keys()))

    # Step 4: pick a TREE model, because SHAP's TreeExplainer needs one
    model = None
    for name in models:
        if "xgb" in name.lower():
            model = models[name]
    if model is None:
        for name in models:
            if "lgb" in name.lower() or "lightgbm" in name.lower():
                model = models[name]
    if model is None:
        raise ValueError("No xgboost/lightgbm model in: " + str(list(models.keys())))

    X_test = test[features].reset_index(drop=True)
    y_test = test["target"].to_numpy()
    rule_score = test["snap_steps_open"].to_numpy() + 0.0
    trade_days = test["trade_date"].to_numpy()
    return model, X_test, y_test, rule_score, trade_days


def load_demo_inputs():
    """Small stand-in data just to prove the code runs."""
    from xgboost import XGBClassifier
    rng = np.random.default_rng(0)
    n = 4000
    X = pd.DataFrame({"open_steps": rng.integers(0, 5, n),
                      "notional": rng.random(n),
                      "noise": rng.random(n)})
    chance = 1 / (1 + np.exp(-(1.2 * X["open_steps"] + 0.8 * X["notional"] - 4.5)))
    y = (rng.random(n) < chance).astype(int)
    half = n // 2
    model = XGBClassifier(n_estimators=80, max_depth=3, verbosity=0)
    model.fit(X[:half], y[:half])
    X_test = X[half:].reset_index(drop=True)
    y_test = y[half:]
    trade_days = np.arange(len(y_test)) // 25
    return model, X_test, y_test, X_test["open_steps"].values, trade_days


def main():
    use_demo = "--demo" in sys.argv
    if use_demo:
        model, X_test, y_test, rule_score, trade_days = load_demo_inputs()
    else:
        model, X_test, y_test, rule_score, trade_days = load_real_inputs()

    print("NOTE: every number below comes from SYNTHETIC data.\n")
    os.makedirs("reports", exist_ok=True)

    # ---------- Part 1: bootstrap ranges ----------
    if use_demo:
        model_score = model.predict_proba(X_test)[:, 1]
    else:
        from src.models.train_baseline import predict      # same as Day 6
        model_score = np.asarray(predict(model, X_test))
        # Day 8: save the test scores (SYNTHETIC data)
    if not use_demo:
        out = pd.DataFrame({
            "trade_date": trade_days,
            "failed": y_test,
            "model_score": model_score,
            "open_steps": rule_score,
        })
        out.to_csv("reports/test_scores_t2100.csv", index=False)
    table, all_scores = bootstrap_pr_auc(
        y_test, {"rule": rule_score, "model": model_score},
        how_many=1000, seed=42, trade_days=trade_days)
    print("PR-AUC with 95% range:")
    print(pd.DataFrame(table).to_string(index=False))
    print("\nModel vs rule:", compare_two(all_scores, "model", "rule"))

    # ---------- Part 2: SHAP ----------
    X_used, values = get_shap_values(model, X_test)
    table = importance_table(X_used, values)
    print("\nInputs the model relies on most:")
    print(table.to_string(index=False))

    name, share = top_share(X_used, values)
    print(f"\nBiggest input: '{name}' holds {share:.0%} of all push.")

    save_bar_chart(table, "reports/shap_t2100_bar.png")
    table.to_csv("reports/shap_t2100_importance.csv", index=False)

    # the sampled trade with the highest total push toward failure
    worst_row = int(np.argmax(values.sum(axis=1)))
    print("\nWhy the most worrying sampled trade is flagged:")
    for line in reasons_for_one_trade(X_used, values, worst_row):
        print("  -", line)


if __name__ == "__main__":
    main()