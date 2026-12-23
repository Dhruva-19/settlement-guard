# Settlement Guard: Day 6 Summary

**Note: all trade data in this project is SYNTHETIC (made up by code, seed 42). No real bank or exchange data is used. Every result below is about our made-up world.**

## What we did today (Day 6)
Built "snapshot features": a photo of each trade's open steps BEFORE the first deadline, then tested if it helps.

- NEW `src/features/snapshot_features.py` (3 photo times + a safety guard that refuses a photo after 07:30 on T+1).
- NEW `src/models/train_snapshot.py` (rule baseline + logistic + LightGBM + XGBoost, scored on ALL trades and on OPEN-ONLY trades).
- NEW `tests/test_snapshot.py` (5 tests). **19 tests pass in total.**
- Outputs: `reports/day6_results.csv`, `data/processed/model_table_*.csv`.
- Small fixes: `docs/rules_register.md` and a comment in `src/config.py` (circular date confirmed).

## Rule checked today
- SEBI circular SEBI/HO/MRD/MRD-PoD-2/P/CIR/2024/137, dated **10-Oct-2024**, title "Change in timing for securities payout in the Activity schedule for T+1 Rolling Settlement". NSE's page says it moved final pay-out from 13:30 to **15:30**. Rule stays 15:30. (Full PDF text not read line by line.)

## Design decisions (made by me, explained simply)
- **Photo rule:** a photo may use only events before the photo time. After a deadline passes, "not done" already means "failed", so the code refuses it.
- **3 photo times (our choice, not market rules):** T 16:00 (after market close), T 21:00 (before ops go quiet), T+1 07:00 (before the 07:30 custodian cut-off).
- **Open-only scoring:** ops only review trades that still have an open step, so we also score only those.

## Results (TEST period, SYNTHETIC data, PR-AUC)
| Photo | Rule (steps open) | Logistic | LightGBM | XGBoost | Day 5 (no photo) |
|---|---|---|---|---|---|
| T 16:00 | 0.116 | 0.235 | 0.239 | 0.247 | ~0.11 |
| T 21:00 | 0.383 | 0.482 | 0.504 | 0.504 | ~0.11 |
| T+1 07:00 | 0.762 | 0.820 | 0.815 | 0.816 | ~0.11 |

Open trades fail: 5% at 16:00, 17% at 21:00, 69% at 07:00. Trades with nothing open never fail.

## Honest weak points
1. In our made-up world, "all steps done before the first deadline = cannot fail" is built into the generator. Real data is messier. Do not claim this on real data.
2. At 07:00 the simple rule almost matches the models (0.76 vs 0.82). The ML adds more at 21:00 (0.38 -> 0.50) and 16:00 (0.12 -> 0.24).
3. Real trade-off: earlier photo = more warning time but weaker prediction. The ops-time-saved simulation (Day 12) should use this.
4. PR-AUC differences between models are not yet checked with bootstrap ranges.
5. Day 5 numbers are from the Day 5 report; same seed, same data, so comparable.

## Word list (new today)
- **Snapshot:** a photo of what is known at one moment, using only the past.
- **Open step:** a step (allocation, SSI, custodian, pay-in ready) not done at photo time.
- **Lead time:** how many hours before the deadline we can warn.
- **Rule baseline:** a no-learning rule used to check if ML adds value.

## Done
- Snapshot features, guard, tests, results at 3 photo times. Circular date confirmed.

## Next (Day 7)
- SHAP explainability (explain WHY a trade is risky) on the T 21:00 model, plus bootstrap ranges for Day 6 scores.

## Open issues
- Read the SEBI circular PDF text directly (optional).
- 07:30 custodian cut-off still needs a 2025/2026 NSE Clearing circular.
- Holidays, internal-shortage auction and direct pay-out not modelled.
- Add `shap` to requirements.txt on Day 7.
