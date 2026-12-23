"""
Settlement Guard - Day 5 baseline models (SYNTHETIC data only)

Run from the project root:
    python -m src.models.train_baseline

Compares: random order, Logistic Regression, LightGBM, XGBoost.

Only ~3% of trades fail, so plain "accuracy" is useless (always saying "no fail" gives 97%).
We use rank-based scores instead:
  PR-AUC          how well the few failures are ranked on top (random = the fail rate, about 0.03)
  recall@top K%   if ops review only the riskiest K% of trades, what share of real fails did we catch?
  lift@top K%     how many times better than random picking
Early stopping uses the VALID period. The TEST period is scored only once at the end.
"""
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")                       # draw pictures without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config as C
from src.features.build_features import BASE_FEATURES, HISTORY_FEATURES, OLD_PROXY

# LightGBM prints a harmless "eval_set is deprecated" warning on new versions. Hide it.
warnings.filterwarnings("ignore", message=".*eval_set.*")

TOP_KS = (0.05, 0.10, 0.20)


def top_k_report(y, score, ks=TOP_KS):
    """Review only the top K% riskiest trades: how many real fails do we catch?"""
    y = np.asarray(y)
    order = np.argsort(-score, kind="stable")        # riskiest first
    y_sorted = y[order]
    total_fails = y_sorted.sum()
    base_rate = y_sorted.mean()

    result = {}
    for k in ks:
        n_review = max(1, int(round(len(y) * k)))
        caught = y_sorted[:n_review].sum()
        result[f"recall@{int(k * 100)}%"] = caught / total_fails
        result[f"precision@{int(k * 100)}%"] = caught / n_review
        result[f"lift@{int(k * 100)}%"] = (caught / n_review) / base_rate
    return result


def evaluate(y, score):
    result = {"pr_auc": average_precision_score(y, score),
              "roc_auc": roc_auc_score(y, score),
              "base_rate": float(np.mean(y))}
    result.update(top_k_report(y, score))
    return result


def fit_models(X_train, y_train, X_valid, y_valid):
    """Trains the 3 models and returns them in a dictionary."""
    models = {}

    # 1) Logistic Regression: simple straight-line model (needs scaled inputs)
    log_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    log_model.fit(X_train, y_train)
    models["logistic"] = log_model

    # 2) LightGBM: many small decision trees, each fixing the mistakes of the last
    lgb_model = lgb.LGBMClassifier(
        n_estimators=2000, learning_rate=0.03, num_leaves=15, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
        random_state=C.SEED, verbose=-1)
    lgb_model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], eval_metric="average_precision",
                  callbacks=[lgb.early_stopping(100, verbose=False)])     # stop when VALID stops improving
    models["lightgbm"] = lgb_model

    # 3) XGBoost: same family as LightGBM, built a bit differently
    xgb_model = xgb.XGBClassifier(
        n_estimators=2000, learning_rate=0.03, max_depth=4, min_child_weight=5,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, eval_metric="aucpr",
        early_stopping_rounds=100, random_state=C.SEED, n_jobs=4)
    xgb_model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
    models["xgboost"] = xgb_model
    return models


def predict(model, X):
    """Probability of failing for each trade."""
    return model.predict_proba(X)[:, 1]


def main():
    # ---- Step 1 : load the table and cut it by time ----
    df = pd.read_csv("data/processed/model_table.csv", parse_dates=["trade_date"])
    train = df[df["split"] == "train"]
    valid = df[df["split"] == "valid"]
    test = df[df["split"] == "test"]

    # ---- Step 2 : 3 input sets (ablation = swap one input to see if it matters) ----
    feature_sets = {
        "A_base+history (main)": BASE_FEATURES + HISTORY_FEATURES,
        "B_base+old_proxy": BASE_FEATURES + OLD_PROXY,
        "C_base_only": BASE_FEATURES,
    }

    # ---- Step 3 : train every model on every input set and score it ----
    rows, pr_curves, importances = [], {}, {}
    rng = np.random.default_rng(C.SEED)

    for set_name, features in feature_sets.items():
        models = fit_models(train[features], train["target"], valid[features], valid["target"])
        for model_name, model in models.items():
            for part_name, part in (("valid", valid), ("test", test)):
                score = predict(model, part[features])
                row = evaluate(part["target"], score)
                row["brier"] = brier_score_loss(part["target"], score)
                rows.append({"feature_set": set_name, "model": model_name, "period": part_name, **row})
                if part_name == "test" and set_name.startswith("A"):
                    pr_curves[model_name] = precision_recall_curve(part["target"], score)
            if set_name.startswith("A") and model_name in ("lightgbm", "xgboost"):
                imp = pd.Series(model.feature_importances_, index=features)
                importances[model_name] = (imp / imp.sum()).sort_values(ascending=False)

    # ---- Step 4 : random order = the floor every model must beat (average of 20 shuffles) ----
    for part_name, part in (("valid", valid), ("test", test)):
        shuffles = [evaluate(part["target"], rng.random(len(part))) for _ in range(20)]
        avg = {key: float(np.mean([s[key] for s in shuffles])) for key in shuffles[0]}
        rows.append({"feature_set": "-", "model": "random_order", "period": part_name, **avg})

    # ---- Step 5 : save results ----
    results = pd.DataFrame(rows)
    Path("reports").mkdir(exist_ok=True)
    results.to_csv("reports/day5_results.csv", index=False)
    top10 = {name: imp.head(10).round(4).to_dict() for name, imp in importances.items()}
    json.dump(top10, open("reports/day5_importances.json", "w"), indent=2)

    plt.figure(figsize=(6, 4.5))
    for model_name, (precision, recall, _) in pr_curves.items():
        plt.plot(recall, precision, label=model_name)
    plt.axhline(test["target"].mean(), ls="--", c="grey", label="random (base rate)")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.title("Test period, SYNTHETIC data")
    plt.tight_layout()
    plt.savefig("reports/day5_pr_curve.png", dpi=130)

    # ---- Step 6 : print a short table ----
    cols = ["feature_set", "model", "period", "pr_auc", "roc_auc", "recall@10%", "precision@10%", "lift@10%"]
    pd.set_option("display.width", 200)
    print("TEST period (SYNTHETIC data):")
    print(results[results["period"] == "test"][cols].round(3).to_string(index=False))
    print("\nVALID period:")
    print(results[results["period"] == "valid"][cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
