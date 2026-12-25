"""Day 12: the logic behind the dashboard (no screen code here). ALL DATA IS SYNTHETIC."""
import pandas as pd

from src.simulation import queue_sim_day11 as Q

STEP_NAMES = {
    "SSI_MATCHED": "Delivery details not matched",
    "CUSTODIAN_CONFIRMED": "Custodian not confirmed",
    "FUNDS_READY": "Buyer's money not ready",
    "SECURITIES_READY": "Seller's shares not ready",
}

# Simple names for the inputs that matter most. Others show their code name.
INPUT_NAMES = {
    "notional_vs_client_avg": "Trade size compared with client's usual", # Day 11 change
    "snap_steps_open": "Number of steps still open at 21:00",
    "snap_any_open": "Anything still open at 21:00 (1 = yes)",
    "snap_ssi_done": "Delivery details matched by 21:00 (1 = yes)",
    "snap_payin_done": "Money or shares ready by 21:00 (1 = yes)",
    "snap_cust_done": "Custodian confirmed by 21:00 (1 = yes)",
    "snap_alloc_done": "Trade split to accounts by 21:00 (1 = yes)",
    "snap_alloc_delay_min": "Minutes taken to split the trade (-1 = not done)",
    "snap_min_since_alloc": "Minutes since the split (-1 = not done)",
    "ssi_on_file": "Delivery details saved earlier (1 = yes)",
    "client_past_fail_rate": "Client's past failure rate",
    "client_recent_fail_rate": "Client's failure rate, last 30 days",
    "is_amended": "Trade was changed after booking (1 = yes)",
}


def clock(minute):
    return f"{int(minute) // 60:02d}:{int(minute) % 60:02d}"


def build_queue(day_trades, open_steps, now):
    """Rank one settlement day's open trades at time `now`, in our Day 11 order.

    day_trades needs: trade_id, side, notional_inr, exec_minute_of_day, score
    open_steps needs: trade_id, step, deadline_minute, done_minute
    """
    rows = []
    for row in day_trades.itertuples(index=False):
        mine = open_steps[open_steps["trade_id"] == row.trade_id]
        if mine.empty:
            continue
        trade = {"score": row.score, "exec": row.exec_minute_of_day,
                 "steps": list(zip(mine["deadline_minute"], mine["done_minute"]))}
        if not Q.on_screen(trade, now):
            continue                                   # finished, or already late

        still_open = mine[mine["done_minute"] > now].sort_values("deadline_minute")
        deadline = Q.next_deadline(trade, now)
        rows.append({
            "sort_key": Q.sort_key("model_time", trade, now)[0],
            "Trade": row.trade_id,
            "Side": row.side,
            "Value (₹)": round(row.notional_inr),
            "Model risk": row.score,
            "Next deadline": clock(deadline),
            "Minutes left": int(deadline - now),
            "Still open": ", ".join(STEP_NAMES[s] for s in still_open["step"]),
        })
    if not rows:
        return pd.DataFrame()
    queue = pd.DataFrame(rows).sort_values("sort_key").drop(columns="sort_key")
    queue.insert(0, "Rank", range(1, len(queue) + 1))
    return queue.reset_index(drop=True)


def plain_reasons(X, values, how_many=4):
    """Biggest SHAP pushes for the ONE trade in the first row of X."""
    pushes = values[0]
    order = sorted(range(len(pushes)), key=lambda i: -abs(pushes[i]))[:how_many]
    rows = []
    for i in order:
        name = X.columns[i]
        rows.append({"What the model looked at": INPUT_NAMES.get(name, name),
                     "Value": round(float(X.iloc[0, i]), 3),
                     "Effect": "raises risk" if pushes[i] > 0 else "lowers risk",
                     "Strength": round(float(abs(pushes[i])), 2)})
    return pd.DataFrame(rows)
