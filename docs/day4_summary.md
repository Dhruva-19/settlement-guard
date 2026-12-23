# Settlement Guard: Day 4 Summary

**Note: all trade data in this project is SYNTHETIC (made up by code, seed 42). No real bank or exchange data is used.**

## What we did today (Day 4)
Locked the synthetic data design, built the trade generator, then verified the open rules against official sources.

- Project folder and zip: `settlement-guard.zip`.
- `src/config.py`: every rule number tagged VERIFIED or ASSUMPTION.
- `src/data_gen/generate_trades.py`: 60,000 synthetic trades and about 280,000 lifecycle events.
- `tests/test_generator.py`: 9 tests.
- Docs: `rules_register.md`, `data_design.md`, `day3_summary.md`.

## Verification results (checked 19-Dec-2026)
- **Correction:** the 08:00 pay-in I used first was wrong for normal trades. It is for auction type A on a holiday-compressed day (NCL/CMPT/72224). Fixed in code.
- Normal T+1 (type M): securities in pool account by **10:30**, funds pay-in **11:00**, pay-out **13:30** [CORRECTED on Day 5: final pay-out is 15:30, see rules_register.md] (NSE Clearing website and Settlement FAQ).
- Custodian confirmation cut-off **07:30 on T+1** (NCL/CMPT/53165, Aug 2022). Not re-checked in a 2026 circular.
- SEBI circular behind T+1: **SEBI/HO/MRD2/DCAP/P/CIR/2021/628** (07-Sep-2021, optional T+1 from 01-Jan-2022). Compulsory T+1 from 27-Jan-2023 came through NSE Clearing circular NCL/CMPT/54973.
- Market hours **09:15 to 15:30** confirmed.

## Simple word list used today
- **Allocation:** deciding which client account a trade belongs to.
- **Custodian:** a bank that holds big investors' shares and money. It must confirm the trade.
- **SSI (standing settlement instructions):** saved details of where to send money or shares.
- **Pay-in:** the client side sends money or shares to the clearing house.
- **Pay-out:** the clearing house sends them to the other side.
- **Auction:** if shares are short, the exchange buys them in an auction. This is a cost.
- **FPI:** foreign investor. **Leakage:** the model sees information that would not exist at prediction time.

## Result of the run (after the fix)
- 60,000 trades, fail rate 2.88% (our assumption, not a real market figure).
- Causes: details mismatch 627, slow ops 428, missing SSI 261, funds shortage 217, securities shortage 197.

## Honest weak points
1. The model learns rules we wrote. Never claim real-world accuracy.
2. `client_fail_rate_proxy` is fixed per client. Replace it with a rolling past fail rate in Day 5.
3. Only about 3% fail, so use PR-AUC and recall at top-K, not accuracy.
4. No holidays, no partial settlement, no BSE. The SSI deadline and all delays are our assumptions.

## Done
- Folder, generator, tests, docs, rules verified and one error corrected.

## Next (Day 5)
- Feature pipeline: leak-safe rolling client fail rate, time-based train/validation/test split.
- XGBoost/LightGBM baseline, measured with PR-AUC.

## Open issues
- Re-check the 07:30 custodian cut-off in a 2025/2026 NSE Clearing circular.
- The 10:30 (securities) and 11:00 (funds) figures come from NSE Clearing web pages. Look for the circular that states them.
