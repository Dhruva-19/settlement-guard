"""Bootstrap ranges for PR-AUC.   ALL DATA IS SYNTHETIC.

In simple words:
  Our test set is only ONE made-up sample of trades.
  We "re-draw" a new test set from it many times (picking trades at random,
  the same trade can be picked twice), and score each new set.
  The middle 95% of all these scores is the "95% range".
"""
import numpy as np
from sklearn.metrics import average_precision_score


def redraw_by_trade(number_of_trades, rng):
    """Pick trade row numbers at random (with repeats)."""
    rows = rng.integers(0, number_of_trades, size=number_of_trades)
    return rows


def redraw_by_day(trade_days, rng):
    """Pick whole DAYS at random, and take all trades of those days.
    Better, because trades on the same day are linked to each other."""
    trade_days = np.asarray(trade_days)
    all_days = np.unique(trade_days)
    picked_days = rng.choice(all_days, size=len(all_days), replace=True)

    rows = []
    for day in picked_days:
        rows_of_this_day = np.where(trade_days == day)[0]
        rows.extend(rows_of_this_day)
    return np.array(rows)


def bootstrap_pr_auc(y_true, scores_by_name, how_many=1000, seed=42, trade_days=None):
    """y_true        : 0/1 array (1 = trade failed)
    scores_by_name: for example {"rule": rule_scores, "model": model_scores}
    trade_days    : optional array with the trade date of each row
    Returns: (table, all_scores)"""
    y_true = np.asarray(y_true)
    rng = np.random.default_rng(seed)
    names = list(scores_by_name.keys())

    # one empty list per name, to collect the scores of every re-draw
    all_scores = {}
    for name in names:
        all_scores[name] = []

    for i in range(how_many):
        # Step 1: re-draw a new test set
        if trade_days is None:
            rows = redraw_by_trade(len(y_true), rng)
        else:
            rows = redraw_by_day(trade_days, rng)

        y_new = y_true[rows]
        if y_new.sum() == 0:
            continue        # no failures in this draw, PR-AUC not possible

        # Step 2: score every name on the SAME new test set
        for name in names:
            scores_new = np.asarray(scores_by_name[name])[rows]
            all_scores[name].append(average_precision_score(y_new, scores_new))

    # Step 3: build the result table
    table = []
    for name in names:
        point = average_precision_score(y_true, np.asarray(scores_by_name[name]))
        low = np.percentile(all_scores[name], 2.5)
        high = np.percentile(all_scores[name], 97.5)
        table.append({"name": name,
                      "pr_auc": round(float(point), 3),
                      "low_95": round(float(low), 3),
                      "high_95": round(float(high), 3)})
    return table, all_scores


def compare_two(all_scores, name_a, name_b):
    """Is A really better than B?
    We take (score A - score B) for every re-draw.
    If the 95% range of this difference does NOT include 0, the gap is real
    (for this synthetic test set)."""
    a = np.array(all_scores[name_a])
    b = np.array(all_scores[name_b])
    difference = a - b
    low = float(np.percentile(difference, 2.5))
    high = float(np.percentile(difference, 97.5))
    gap_is_real = (low > 0) or (high < 0)
    return {"A": name_a, "B": name_b,
            "average_difference": round(float(difference.mean()), 3),
            "low_95": round(low, 3), "high_95": round(high, 3),
            "gap_is_real": gap_is_real}