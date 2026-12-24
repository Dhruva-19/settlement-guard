"""Day 10: train the time-to-failure model and check it on the test period.

All data in this project is SYNTHETIC.
Run from the project folder:  python -m src.models.run_day10
"""
import pandas as pd
from sklearn.metrics import average_precision_score

from src.models import survival_day10 as S


def clock(minute):
    """450 -> '07:30'"""
    return f"{int(minute) // 60:02d}:{int(minute) % 60:02d}"


def main():
    trades = pd.read_csv("data/processed/model_table_T_2100.csv",
                         parse_dates=["snapshot_ts", "settlement_date"])
    events = pd.read_csv("data/raw/trade_events.csv", parse_dates=["actual_ts"])
    open_trades = trades[trades["snap_any_open"] == 1]

    parts, steps = {}, {}
    for name in ["train", "valid", "test"]:
        parts[name] = open_trades[open_trades["split"] == name]
        steps[name] = S.find_open_steps(parts[name], events)

    train_rows = S.make_slot_rows(steps["train"], parts["train"], for_training=True)
    valid_rows = S.make_slot_rows(steps["valid"], parts["valid"], for_training=True)
    model = S.train_model(train_rows, valid_rows)

    test_rows = S.make_slot_rows(steps["test"], parts["test"], for_training=False)
    finish_chance = model.predict_proba(test_rows[S.FEATURES])[:, 1]
    curves = S.add_still_open_chance(test_rows, finish_chance)
    risks = S.step_risks(curves, steps["test"])

    # ---- Check 1: does it rank failing trades as well as Day 6 XGBoost? ----
    # trade risk = risk of its most risky step
    worst = risks.sort_values("miss_chance", ascending=False).drop_duplicates("trade_id")
    scores = parts["test"][["trade_id", "target"]].merge(worst, on="trade_id")
    print("\nTEST period, SYNTHETIC data, open trades:", len(scores))
    print("PR-AUC of time-to-failure model:",
          round(average_precision_score(scores["target"], scores["miss_chance"]), 3),
          "(Day 6 XGBoost: 0.498)")

    # ---- Check 2: is the TIMING right? predicted vs real share still open ----
    merged = curves.merge(steps["test"][["trade_id", "step", "done_minute"]], on=["trade_id", "step"])
    merged["really_open"] = (merged["done_minute"] > merged["slot_minute"]).astype(int)
    # Is it better than giving every trade the AVERAGE curve of its step? (learned from train only)
    plain_rows = S.make_slot_rows(steps["train"], parts["train"], for_training=True)
    average = plain_rows.groupby(["step", "slot_minute"])["finished_now"].mean()
    plain_chance = average.loc[list(zip(test_rows["step"], test_rows["slot_minute"]))].to_numpy()
    plain = S.add_still_open_chance(test_rows, plain_chance)
    plain = plain.merge(steps["test"][["trade_id", "step", "done_minute"]], on=["trade_id", "step"])
    plain_truth = (plain["done_minute"] > plain["slot_minute"]).astype(int)
    print("Timing error (lower is better)")
    print("  average curve:", round(((plain["still_open"] - plain_truth) ** 2).mean(), 4))
    print("  model        :", round(((merged["still_open"] - merged["really_open"]) ** 2).mean(), 4))

    print("\nShare of open steps STILL open (predicted / real)")
    table = merged.groupby(["step", "slot_minute"])[["still_open", "really_open"]].mean()
    for (step, slot), row in table.iterrows():
        if slot in [360, 450, 540, 630, 660]:
            print(f"  {step:<20} {clock(slot)}   {row['still_open']:.1%} / {row['really_open']:.1%}")

    # ---- Check 3: for trades that really failed, do we name the right FIRST missed deadline? ----
    missed = steps["test"][steps["test"]["missed"] == 1]
    real_first = missed.groupby("trade_id")["deadline_minute"].min()

    # simple rule: "the earliest deadline among the open steps"
    rule_guess = steps["test"].groupby("trade_id")["deadline_minute"].min()
    # our model: the deadline of the most risky step
    model_guess = worst.set_index("trade_id")["deadline_minute"]

    print("\nRight first-missed deadline, among", len(real_first), "trades that failed")
    print("  simple rule:", f"{(rule_guess.loc[real_first.index] == real_first).mean():.1%}")
    print("  model      :", f"{(model_guess.loc[real_first.index] == real_first).mean():.1%}")

    # ---- Save for the dashboard later ----
    out = risks[["trade_id", "step", "deadline_minute", "miss_chance", "missed"]].copy()
    out["deadline"] = out["deadline_minute"].apply(clock)
    out["data_source"] = "SYNTHETIC"
    out.to_csv("reports/survival_risks_t2100.csv", index=False)
    print("\nSaved reports/survival_risks_t2100.csv (SYNTHETIC data)")


if __name__ == "__main__":
    main()
