# Settlement Guard: Day 5 Summary

**Note: all trade data in this project is SYNTHETIC (made up by code, seed 42). No real bank or exchange data is used. Every result below is about our made-up world.**

## What we did today (Day 5)
Fixed two rules, built a leak-safe feature pipeline, split the data by time, trained baseline models.

- `src/config.py`: pay-out changed 13:30 -> **15:30**. Not used in the fail label, so no data changed (still 60,000 trades, 2.88% fail).
- `src/features/build_features.py`: rolling client history + time split.
- `src/models/train_baseline.py`: random, logistic, LightGBM, XGBoost + ablation.
- `src/models/bootstrap_ci.py`: confidence ranges (how much is luck).
- `tests/test_features.py`: 5 new leakage tests. **14 tests pass.**
- Outputs in `reports/`: `day5_results.csv`, `day5_bootstrap_ci.csv`, `day5_pr_curve.png`.

## Rules checked today
- Pay-in of securities and funds by **11:00** on T+1; custodian confirmation by **07:30** on T+1 (SEBI T+1 schedule, your screenshot of sebi.gov.in Chapter-3, page 3 of 32; document title/date not visible).
- Final pay-out **15:30** (NSE Clearing page updated 10-Mar-2026, citing SEBI/HO/MRD/MRD-PoD-2/P/CIR/2024/137, 10-Oct-2024). The old SEBI table still shows 13:30, so older documents disagree.
- NSE asks for securities by 10:30, earlier than SEBI's 11:00. We use 10:30 for sellers, 11:00 for buyers.

## Design decisions (made by me, explained simply)
- **Fail label** = missed a pay-in, SSI or custodian deadline. Pay-out is a result, not a cause, so it is not in the label.
- **Prediction time** = 15:30 on the trade day (market close). We know all trades of that day. We know an older trade's result only after its own cut-off passed.
- **Split by date**: train 6-Jan to 1-Aug-2025 (35,590 trades), valid 4-Aug to 10-Oct (12,487), test 13-Oct to 19-Dec (11,923; 352 fails). Never random.

## Results (TEST period, SYNTHETIC data)
| Model | PR-AUC | Recall @ top 10% | Lift @ top 10% |
|---|---|---|---|
| Random order | 0.030 | 0.10 | 1.0x |
| Logistic | 0.110 | 0.31 | 3.1x |
| LightGBM | 0.106 | 0.30 | 3.0x |
| XGBoost | 0.109 | 0.30 | 3.0x |

Reviewing only the riskiest 10% of trades catches about 30% of failures (random catches 10%). 95% ranges for PR-AUC are about 0.08 to 0.145, so the three models are **not different from each other**.

## Honest weak points
1. The signal is modest. Our fails depend a lot on random delays, so there is a low ceiling.
2. Logistic matches the boosted trees. Do not say "XGBoost beats the baseline". Say "tree models do not add much on this data".
3. The new rolling client history adds nothing yet. A client has only about 3 fails in a year, too few to learn from.
4. The old `client_fail_rate_proxy` scores slightly higher (PR-AUC 0.117 to 0.119), but this is inside the noise. It is a noisy copy of our hidden "error-prone" trait, not built from past outcomes, so it is kept out of the main model (ablation only).
5. Feature importances from LightGBM and XGBoost are different kinds of numbers. Do not quote them. SHAP (Day 7) will do this properly.
6. Tuning was light. The data is synthetic, so never claim real-world accuracy.

## Word list (new today)
- **PR-AUC:** one score for how well the model ranks the few failures on top. Random = the fail rate (0.03). Higher is better.
- **Recall @ top 10%:** if ops review only the riskiest 10%, what share of real fails did we catch?
- **Lift:** how many times better than random picking.
- **Time-based split:** train on the past, test on the future, like real life.
- **Ablation:** remove or swap one input to see if it matters.
- **Bootstrap:** re-shuffle the test trades many times to see how much a score moves by luck.
- **Baseline:** a simple first model that later models must beat.

## Done
- Rules fixed and sourced, features built and tested for leakage, 3 models and a random floor measured.

## Next (Day 6) - my proposal
- Add **snapshot features**: what ops actually know on the morning of T+1 (e.g. at 07:00: is allocation done? SSI matched? custodian confirmed?), built only from events before that time. This is where real early-warning power should appear, and it is what the LSTM/time-to-failure models need.
- Re-measure with PR-AUC and recall@top-K.

## Open issues
- Find the title and date of the SEBI document in the screenshot, and read SEBI/HO/MRD/MRD-PoD-2/P/CIR/2024/137 and NCL/CMPT66689 directly.
- The 07:30 custodian cut-off still needs a 2025/2026 NSE Clearing circular.
- Internal-shortage auction and direct pay-out are not modelled yet.
- Attach `settlement-guard.zip` at the start of Day 6.
