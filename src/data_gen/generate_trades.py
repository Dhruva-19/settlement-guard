"""
Settlement Guard - SYNTHETIC trade generator (Day 4)

Run from the project root:
    python -m src.data_gen.generate_trades

It writes 3 files into data/raw/:
    trades.csv         one row per trade (inputs + outcome)
    trade_events.csv   one row per step of each trade, with the time it happened
    DATA_CARD.md       a short note saying the data is SYNTHETIC

ALL DATA IS SYNTHETIC (made up by code). The step order and the delay numbers
are our ASSUMPTIONS. Only the cut-off times come from real circulars (see config.py).

How a trade lives (the "lifecycle"):
    EXECUTED -> ALLOCATION_CONFIRMED -> (CUSTODIAN_CONFIRMED) -> SSI_MATCHED -> FUNDS/SECURITIES READY
A trade FAILS if one of these steps is finished after its deadline.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C

CLIENT_TYPES = ["FPI", "DOMESTIC_INSTITUTION", "MUTUAL_FUND", "RETAIL"]
CLIENT_TYPE_PROB = [0.20, 0.30, 0.20, 0.30]
CUSTODIAL_TYPES = {"FPI", "DOMESTIC_INSTITUTION", "MUTUAL_FUND"}   # these clients use a custodian bank


# ----------------------------------------------------------------------
# Small helper functions
# ----------------------------------------------------------------------
def sigmoid(x):
    """Turns any number into a probability between 0 and 1."""
    return 1.0 / (1.0 + np.exp(-x))


def random_delay(rng, median_minutes, sigma, size):
    """A random delay in minutes. Most delays are close to the median, a few are very long."""
    return rng.lognormal(np.log(median_minutes), sigma, size)


def apply_ops_sleep(finish_minute, gap_days, rng):
    """
    Ops teams sleep at night. If a step would finish while ops are asleep,
    it really finishes when ops restart in the morning (plus a small random wait).
    """
    restart_minute = gap_days * 1440 + C.OPS_RESTART_MIN
    is_asleep = (finish_minute > C.OPS_QUIET_START_MIN) & (finish_minute < restart_minute)
    small_wait = rng.exponential(20, size=len(finish_minute))
    return np.where(is_asleep, restart_minute + small_wait, finish_minute)


def minutes_to_timestamp(trade_dates, minutes):
    """Minutes after midnight of the trade date -> a real timestamp. NaT if the step never happens."""
    minutes = np.asarray(minutes, dtype=float)
    is_real = np.isfinite(minutes)
    ts = pd.Series(trade_dates) + pd.to_timedelta(np.where(is_real, minutes, 0.0), unit="m")
    return ts.where(is_real, pd.NaT).dt.round("s")


# ----------------------------------------------------------------------
# Main generator
# NOTE: the ORDER of the random calls matters. Same seed + same order = same data every time.
# ----------------------------------------------------------------------
def generate(n_trades=C.N_TRADES, seed=C.SEED):
    rng = np.random.default_rng(seed)
    n = n_trades

    # ---------- Step 1 : calendar (weekends skipped, holidays NOT modelled) ----------
    all_days = pd.bdate_range(C.START_DATE, periods=C.N_TRADE_DAYS + 5)
    day_busyness = np.exp(rng.normal(0, 0.25, C.N_TRADE_DAYS))          # some days are busier
    day_idx = rng.choice(C.N_TRADE_DAYS, size=n, p=day_busyness / day_busyness.sum())

    trade_date = np.asarray(all_days[day_idx])
    settle_date = np.asarray(all_days[day_idx + C.SETTLEMENT_CYCLE_DAYS])    # T+1 working day
    gap_days = ((settle_date - trade_date) / np.timedelta64(1, "D")).astype(int)   # 1, or 3 over a weekend

    day_trade_count = np.bincount(day_idx, minlength=C.N_TRADE_DAYS)[day_idx]
    day_load_ratio = day_trade_count / (n / C.N_TRADE_DAYS)             # 1.0 = a normal day

    # ---------- Step 2 : clients (some traits are hidden, some are visible to ops) ----------
    client_type_of = rng.choice(CLIENT_TYPES, size=C.N_CLIENTS, p=CLIENT_TYPE_PROB)
    error_prone = rng.beta(1.5, 30, C.N_CLIENTS)                        # HIDDEN trait: how error-prone (mean about 4.7%)
    typical_size_of = np.exp(rng.normal(np.where(client_type_of == "RETAIL", 11.5, 16.0), 1.0))
    has_ssi_of = np.where(client_type_of == "RETAIL", True, rng.random(C.N_CLIENTS) > 0.04)
    fail_proxy_of = rng.binomial(40, error_prone) / 40.0                # VISIBLE: a noisy copy of the hidden trait
    weights = rng.pareto(1.5, C.N_CLIENTS) + 1.0                        # a few clients trade a lot
    client_idx = rng.choice(C.N_CLIENTS, size=n, p=weights / weights.sum())

    # when did each client join? (half are new clients, half are old)
    first_trade_day = np.full(C.N_CLIENTS, C.N_TRADE_DAYS, dtype=int)
    np.minimum.at(first_trade_day, client_idx, day_idx)
    joined_before = np.where(rng.random(C.N_CLIENTS) < 0.5,
                             rng.integers(0, 25, C.N_CLIENTS), rng.integers(100, 700, C.N_CLIENTS))
    onboard_day = first_trade_day - joined_before
    client_age_days = day_idx - onboard_day[client_idx]
    is_new_client = client_age_days <= 30

    # copy the client facts onto every trade of that client
    client_type = client_type_of[client_idx]
    requires_custodian = np.isin(client_type, list(CUSTODIAL_TYPES))
    ssi_on_file = has_ssi_of[client_idx]
    client_fail_rate_proxy = fail_proxy_of[client_idx]
    client_error_prone = error_prone[client_idx]

    # ---------- Step 3 : securities ----------
    sec_tier_of = rng.choice([1, 2, 3], size=C.N_SECURITIES, p=[0.6, 0.3, 0.1])   # 1 = easy to trade, 3 = hard
    sec_price_of = np.exp(rng.normal(np.log(800), 1.0, C.N_SECURITIES)).round(2)
    sec_idx = rng.integers(0, C.N_SECURITIES, n)
    price = sec_price_of[sec_idx]
    tier = sec_tier_of[sec_idx]

    # ---------- Step 4 : the trade itself ----------
    side = rng.choice(["BUY", "SELL"], size=n)
    size_ratio = np.exp(rng.normal(0, 0.7, n))                          # trade size compared with the client's normal size
    notional = typical_size_of[client_idx] * size_ratio
    qty = np.maximum(1, np.round(notional / price)).astype(int)
    notional = (qty * price).round(2)
    notional_vs_avg = notional / typical_size_of[client_idx]
    is_amended = rng.random(n) < np.where(requires_custodian, 0.08, 0.04)
    market_minutes = C.MARKET_CLOSE_MIN - C.MARKET_OPEN_MIN
    exec_min = C.MARKET_OPEN_MIN + market_minutes * rng.beta(0.8, 0.8, n)    # busy at open and close

    # deadlines in "minutes after midnight of the trade day"
    cutoff_payin = gap_days * 1440 + np.where(side == "BUY", C.FUNDS_PAYIN_CUTOFF_MIN,
                                              C.SECURITIES_PAYIN_CUTOFF_MIN)
    cutoff_ssi = gap_days * 1440 + C.SSI_CUTOFF_MIN
    cutoff_custodian = gap_days * 1440 + C.CUSTODIAN_CONFIRM_CUTOFF_MIN

    # ---------- Step 5 : hidden problems (the rules WE put into this made-up world) ----------
    load_multiplier = 0.8 + 0.4 * np.clip(day_load_ratio, 0.5, 2.0)     # busy day = slower ops

    # (a) details mismatch between broker and custodian
    logit_mismatch = (-4.4 + 1.3 * is_amended + 0.9 * is_new_client
                      + 0.5 * (client_type == "FPI") + 8.0 * client_error_prone)
    has_mismatch = rng.random(n) < sigmoid(logit_mismatch)

    # (b) shortage of funds (buyer) or securities (seller)
    logit_shortage = (-4.7 + 0.8 * np.clip(np.log(notional_vs_avg), -2, 3)
                      + 0.8 * ((tier == 3) & (side == "SELL"))
                      + 0.6 * ((side == "BUY") & (client_type == "RETAIL"))
                      + 6.0 * client_error_prone + 0.8 * (day_load_ratio > 1.2))
    has_shortage = rng.random(n) < sigmoid(logit_shortage)

    ssi_missing = ~ssi_on_file
    mismatch_never_fixed = has_mismatch & (rng.random(n) < 0.12)        # 12% of problems are never fixed in time
    shortage_never_fixed = has_shortage & (rng.random(n) < 0.12)

    # ---------- Step 6 : lifecycle times (minutes after midnight of the trade day) ----------
    # 6a. allocation (who gets how many shares)
    alloc_delay = np.where(requires_custodian, random_delay(rng, 25, 0.6, n), random_delay(rng, 5, 0.5, n))
    mismatch_delay = np.where(has_mismatch, random_delay(rng, 480, 0.8, n), 0.0)
    t_alloc = apply_ops_sleep(exec_min + alloc_delay * load_multiplier + mismatch_delay, gap_days, rng)
    t_alloc = np.where(mismatch_never_fixed, np.inf, t_alloc)           # inf = never happens

    # 6b. custodian confirmation (only for clients who use a custodian; NaN = step not needed)
    t_custodian = apply_ops_sleep(t_alloc + random_delay(rng, 90, 0.8, n) * load_multiplier, gap_days, rng)
    t_custodian = np.where(requires_custodian, t_custodian, np.nan)

    # 6c. SSI matched (saved delivery details)
    ssi_delay = random_delay(rng, 30, 0.7, n) + np.where(ssi_missing, random_delay(rng, 600, 0.7, n), 0.0)
    t_ssi = apply_ops_sleep(t_alloc + ssi_delay * load_multiplier, gap_days, rng)

    # 6d. funds (buyer) or securities (seller) ready for pay-in
    payin_delay = random_delay(rng, 120, 0.9, n) + np.where(has_shortage, random_delay(rng, 540, 0.8, n), 0.0)
    t_payin = apply_ops_sleep(t_alloc + payin_delay * load_multiplier, gap_days, rng)
    t_payin = np.where(shortage_never_fixed, np.inf, t_payin)

    # ---------- Step 7 : the outcome (did we miss a deadline?) ----------
    missed_custodian = requires_custodian & (t_custodian > cutoff_custodian)   # NaN compares as False
    missed_ssi = t_ssi > cutoff_ssi
    missed_payin = t_payin > cutoff_payin
    failed = missed_custodian | missed_ssi | missed_payin

    # reason label: later lines overwrite earlier ones, so the strongest cause wins
    fail_reason = np.full(n, "OPS_DELAY", dtype=object)                 # just slow, no hidden problem
    fail_reason = np.where(ssi_missing, "SSI_MISSING", fail_reason)
    fail_reason = np.where(has_shortage & (side == "BUY"), "FUNDS_SHORTAGE", fail_reason)
    fail_reason = np.where(has_shortage & (side == "SELL"), "SECURITIES_SHORTAGE", fail_reason)
    fail_reason = np.where(has_mismatch, "DETAILS_MISMATCH", fail_reason)
    fail_reason = np.where(failed, fail_reason, "NONE")

    # when was the last step finished?
    all_done = np.nanmax(np.vstack([t_alloc, t_custodian, t_ssi, t_payin]), axis=0)

    # minutes late = the worst missed deadline (NaN if a step never happened, so the lateness is unknown)
    late_custodian = np.where(missed_custodian, t_custodian - cutoff_custodian, 0.0)
    late_ssi = np.where(missed_ssi, t_ssi - cutoff_ssi, 0.0)
    late_payin = np.where(missed_payin, t_payin - cutoff_payin, 0.0)
    minutes_late = np.maximum.reduce([late_custodian, late_ssi, late_payin])
    minutes_late = np.where(np.isinf(minutes_late), np.nan, minutes_late)

    # ---------- Step 8 : build the trades table ----------
    trade_day_start = pd.Series(pd.to_datetime(trade_date))
    trades = pd.DataFrame({
        "trade_id": [f"SYN{i:07d}" for i in range(n)],
        "trade_date": pd.to_datetime(trade_date),
        "settlement_date": pd.to_datetime(settle_date),
        "exchange": "NSE",
        "client_id": [f"CLI{c:04d}" for c in client_idx],
        "client_type": client_type,
        "requires_custodian": requires_custodian,
        "security_id": [f"SYN{s:09d}" for s in sec_idx],
        "security_liquidity_tier": tier,
        "side": side,
        "quantity": qty,
        "price": price,
        "notional_inr": notional,
        "notional_vs_client_avg": notional_vs_avg.round(3),
        "is_amended": is_amended,
        "ssi_on_file": ssi_on_file,
        "client_age_days": client_age_days,
        "client_fail_rate_proxy": client_fail_rate_proxy,
        "exec_minute_of_day": exec_min.round(1),
        "day_trade_count": day_trade_count,
        "day_load_ratio": day_load_ratio.round(3),
        "calendar_gap_days": gap_days,
        "minutes_exec_to_cutoff": (cutoff_payin - exec_min).round(1),
        "execution_ts": minutes_to_timestamp(trade_day_start, exec_min),
        "payin_cutoff_ts": minutes_to_timestamp(trade_day_start, cutoff_payin),
        "failed": failed,
        "fail_reason": fail_reason,
        "completion_ts": minutes_to_timestamp(trade_day_start, all_done),
        "minutes_late": np.round(minutes_late, 1),
        "data_source": "SYNTHETIC",
    })

    # ---------- Step 9 : build the events table (one row per step per trade) ----------
    def make_step_rows(step_name, step_time, deadline):
        """Rows for ONE step of all trades. Also marks each row on time / late / never."""
        if deadline is None:
            status = np.where(np.isinf(step_time), "NEVER_COMPLETED", "DONE")
            deadline_ts = pd.NaT
        else:
            status = np.where(np.isnan(step_time), "NOT_REQUIRED",
                     np.where(np.isinf(step_time), "NEVER_COMPLETED",
                     np.where(step_time > deadline, "DONE_LATE", "DONE_ON_TIME")))
            deadline_ts = minutes_to_timestamp(trade_day_start, deadline)
        return pd.DataFrame({
            "trade_id": trades["trade_id"], "step": step_name,
            "deadline_ts": deadline_ts,
            "actual_ts": minutes_to_timestamp(trade_day_start, step_time),
            "status": status, "data_source": "SYNTHETIC"})

    payin_rows = make_step_rows("PAYIN_READY", t_payin, cutoff_payin)
    payin_rows["step"] = np.where(side == "BUY", "FUNDS_READY", "SECURITIES_READY")   # buyer pays funds, seller gives shares

    events = pd.concat([
        make_step_rows("EXECUTED", exec_min, None),
        make_step_rows("ALLOCATION_CONFIRMED", t_alloc, None),
        make_step_rows("CUSTODIAN_CONFIRMED", t_custodian, cutoff_custodian),
        make_step_rows("SSI_MATCHED", t_ssi, cutoff_ssi),
        payin_rows,
    ], ignore_index=True)
    events = events[events["status"] != "NOT_REQUIRED"]
    events = events.sort_values(["trade_id", "actual_ts"], kind="stable").reset_index(drop=True)
    return trades, events


def main():
    out_folder = Path("data/raw")
    out_folder.mkdir(parents=True, exist_ok=True)

    trades, events = generate()
    trades.to_csv(out_folder / "trades.csv", index=False)
    events.to_csv(out_folder / "trade_events.csv", index=False)

    card = ("# DATA CARD\n\n**ALL DATA HERE IS SYNTHETIC (made up by code, seed "
            f"{C.SEED}).** No real bank, exchange or client data.\n\n"
            f"- trades: {len(trades):,}\n"
            f"- failed trades: {int(trades['failed'].sum()):,} ({trades['failed'].mean():.2%})\n"
            "- Cut-off times come from NSE Clearing circulars (see src/config.py). "
            "Step order, delays and problem rates are our assumptions.\n")
    (out_folder / "DATA_CARD.md").write_text(card)

    print(f"trades: {len(trades):,} | events: {len(events):,} | fail rate: {trades['failed'].mean():.2%}")
    print(trades["fail_reason"].value_counts())


if __name__ == "__main__":
    main()
