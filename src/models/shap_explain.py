"""SHAP explanations for the T 21:00 model.   ALL DATA IS SYNTHETIC.

SHAP in simple words:
  For ONE trade, SHAP gives every input a "push" number.
    plus push  = this input made the model MORE worried about failure
    minus push = this input made the model LESS worried
  The scale is "log-odds" (a raw score, not a %). Compare signs and sizes only.

Careful: SHAP shows what the MODEL uses. It does NOT prove a real cause.
"""
import numpy as np
import pandas as pd
import shap


def get_shap_values(model, X, max_rows=3000, seed=42):
    """Returns (X_used, shap_values). Uses up to max_rows trades to stay fast."""
    if len(X) > max_rows:
        X = X.sample(max_rows, random_state=seed)
    X = X.reset_index(drop=True)

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X)

    # Different shap versions give slightly different shapes. Make it simple:
    if isinstance(values, list):
        values = values[1]            # keep the "fails" class
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    return X, values


def importance_table(X, values, top=15):
    """Average size of push for each input. Bigger = model relies on it more."""
    average_push = np.abs(values).mean(axis=0)
    table = pd.DataFrame({"feature": list(X.columns),
                          "average_push": average_push})
    table = table.sort_values("average_push", ascending=False)
    return table.head(top).reset_index(drop=True)


def top_share(X, values):
    """What share of all push belongs to the single biggest input?"""
    average_push = np.abs(values).mean(axis=0)
    biggest = int(average_push.argmax())
    share = average_push[biggest] / average_push.sum()
    return X.columns[biggest], round(float(share), 3)


def reasons_for_one_trade(X, values, row_number, how_many=4):
    """Plain-text reasons for one trade."""
    pushes = values[row_number]
    order = np.argsort(-np.abs(pushes))      # biggest push first
    lines = []
    for i in order[:how_many]:
        if pushes[i] > 0:
            direction = "raises risk"
        else:
            direction = "lowers risk"
        lines.append(f"{X.columns[i]} = {X.iloc[row_number, i]}  ({direction}, {pushes[i]:+.2f})")
    return lines


def save_bar_chart(table, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    flipped = table.iloc[::-1]               # so the biggest bar is on top
    plt.figure(figsize=(7, 5))
    plt.barh(flipped["feature"], flipped["average_push"])
    plt.xlabel("Average push on the score (SYNTHETIC data)")
    plt.title("What the T 21:00 model relies on")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()