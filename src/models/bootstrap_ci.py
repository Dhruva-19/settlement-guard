"""
How much of a score is just luck? (SYNTHETIC data only)

Run from the project root:
    python -m src.models.bootstrap_ci

BOOTSTRAP idea: re-draw the test trades 300 times (with repeats allowed) and score again each time.
The spread of those 300 scores shows how much the result moves by luck alone.
We report the middle 95% of them (the "95% range").
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import config as C
from src.features.build_features import BASE_FEATURES, HISTORY_FEATURES
from src.models.train_baseline import fit_models, predict, top_k_report

warnings.filterwarnings("ignore", message=".*eval_set.*")


def main(n_rounds=300):
    df = pd.read_csv("data/processed/model_table.csv", parse_dates=["trade_date"])
    train = df[df["split"] == "train"]
    valid = df[df["split"] == "valid"]
    test = df[df["split"] == "test"]

    features = BASE_FEATURES + HISTORY_FEATURES
    models = fit_models(train[features], train["target"], valid[features], valid["target"])

    y = test["target"].to_numpy()
    rng = np.random.default_rng(C.SEED)
    rows = []
    for model_name, model in models.items():
        score = predict(model, test[features])
        pr_aucs, recalls = [], []
        for _ in range(n_rounds):
            pick = rng.integers(0, len(y), len(y))          # random trades, repeats allowed
            pr_aucs.append(average_precision_score(y[pick], score[pick]))
            recalls.append(top_k_report(y[pick], score[pick], (0.10,))["recall@10%"])
        rows.append({
            "model": model_name,
            "pr_auc": average_precision_score(y, score),
            "pr_auc_95ci": f"{np.percentile(pr_aucs, 2.5):.3f}-{np.percentile(pr_aucs, 97.5):.3f}",
            "recall@10%_95ci": f"{np.percentile(recalls, 2.5):.3f}-{np.percentile(recalls, 97.5):.3f}",
        })

    result = pd.DataFrame(rows)
    result.to_csv("reports/day5_bootstrap_ci.csv", index=False)
    print(result.round(3).to_string(index=False))
    print("test fails:", int(y.sum()), "of", len(y))


if __name__ == "__main__":
    main()
