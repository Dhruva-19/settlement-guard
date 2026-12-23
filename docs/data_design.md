# Data Design (locked on Day 4)

**All data is SYNTHETIC. Seed 42. Rebuild any time with `python -m src.data_gen.generate_trades`.**

## Definition of a failed trade
A trade is **failed** if, by its cut-off, any required step is late or never done:
- custodian confirmation not done by **T+1 07:30** (only for custodial clients), or
- SSI match not done by **T+1 10:30** (our assumption), or
- securities (SELL) not ready by **T+1 10:30**, or funds (BUY) not ready by **T+1 11:00**.

`fail_reason` = main hidden cause: DETAILS_MISMATCH, SSI_MISSING, FUNDS_SHORTAGE, SECURITIES_SHORTAGE, or OPS_DELAY (just slow, no hidden problem). If several causes exist, the order is: mismatch, shortage, SSI, delay.

## Two tables
**trades.csv** has one row per trade. **trade_events.csv** has one row per step: step name, deadline, actual time, status.
Steps: EXECUTED, ALLOCATION_CONFIRMED, CUSTODIAN_CONFIRMED (custodial only), SSI_MATCHED, FUNDS_READY or SECURITIES_READY.

## Column groups (stops leakage)
| Group | Columns | Use |
|---|---|---|
| IDs / dates | trade_id, trade_date, settlement_date, client_id, security_id, execution_ts, payin_cutoff_ts | not model inputs (client_id may be used for history features) |
| Known at execution (EX_ANTE) | client_type, requires_custodian, side, notional_inr, notional_vs_client_avg, security_liquidity_tier, is_amended, ssi_on_file, client_age_days, client_fail_rate_proxy, exec_minute_of_day, day_trade_count, day_load_ratio, calendar_gap_days, minutes_exec_to_cutoff | model inputs |
| Outcome (after cut-off) | failed, fail_reason, completion_ts, minutes_late | labels only. NEVER inputs |
| Lifecycle | trade_events.csv | used by the sequence model, only events before the snapshot time |

## How failures are created (the hidden rules)
- **Mismatch** is more likely with: amended trade, new client (30 days or less), FPI, error-prone client.
- **Shortage** is more likely with: trade bigger than the client's normal, illiquid SELL, retail BUY, busy day.
- **Missing SSI** adds a long delay (about 10 hours median).
- Busy days make every step slower. Work stops from 21:00 to 05:30.
- 12% of mismatches and shortages are never fixed. The rest are fixed after a random delay, some in time, some too late. This randomness keeps the task from being too easy.

## Known weak points
1. The model learns rules we wrote, so scores say little about real banks.
2. `client_fail_rate_proxy` is fixed per client. Replace it with a rolling past-90-day fail rate in Day 5 (features) to be leak-safe.
3. About 3% of trades fail. Accuracy is useless. Use PR-AUC, recall at top-K, and the simulation.
4. No holidays, no partial settlements, no BSE.
