# Settlement Guard: Day 3 Summary

**Note: all trade data in this project is SYNTHETIC (made up by us). No real bank or exchange data is used.**

## What we did today (Day 3)
Plain-English "why" day. No code today.

- **Problem in one line:** In T+1 settlement, a trade must be fully ready by a cut-off time the next working day. If something is wrong (details do not match, money or shares missing), the trade **fails**. Ops teams check trades first-come-first-served, so risky trades can be checked too late.
- **Our solution:** Predict which trades are likely to fail, estimate how much time is left before they fail, rank the ops queue by urgency, and explain why each trade is risky.
- **Resume value:** Shows end-to-end work (data -> model -> explanation -> dashboard -> proof of benefit) in a banking ops/risk setting.

## Simple word list used today
- **Settlement:** the real swap of money and shares after a trade is agreed.
- **T+1:** settlement happens 1 working day after the trade day (T = trade day).
- **Cut-off time:** the deadline by which a trade must be ready.
- **Failed trade (settlement fail):** trade not settled on time. Can cause penalties, stuck money, and extra work.
- **Ops team:** the people who check and fix trades behind the scenes.
- **First-come-first-served (FCFS):** checking trades in the order they arrived. Our baseline to beat.

## Honest design notes
1. Data is synthetic, so the model learns the rules WE put in. Never claim real-world accuracy. Claim: "built and tested on synthetic data that follows realistic rules".
2. The failure rules in the data must come from verified sources (SEBI/NSE circulars) and be written down clearly.
3. The project has 8 parts. If time is short, finish this core first: data -> XGBoost/LightGBM -> SHAP -> Streamlit dashboard -> simulation. Add LSTM/Transformer, time-to-failure and RAG after.
4. The simulation is the strongest interview point, so it must be fair (same trades, same number of ops staff, only the order changes).

## Done
- Plain-English explanation of problem, solution, and resume value
- Honest weak points listed

## Next (Day 4)
- To be decided by you. Suggested: lock the synthetic data design (which columns, how failures are created).

## Open issues
- Re-check any settlement timing or cut-off number against the official SEBI/NSE circular before using it in code or on the resume.
- Decide the exact definition of "failed trade" for the data (draft from Day 1).

## Basic architecture (6 layers)
1. **Data:** synthetic trade generator -> trade table (CSV/SQLite) with time stamps for each step.
2. **Features:** Pandas turns trades into model inputs.
3. **Models:** XGBoost/LightGBM (fail chance), LSTM/Transformer (reads the steps in order), time-to-failure model.
4. **Explain + rank:** SHAP says why a trade is risky. Ranking score = fail chance x urgency.
5. **App:** Streamlit dashboard + RAG assistant (answers from SEBI/NSE circulars, with source).
6. **Proof:** simulation replays the same trades with limited ops staff, FCFS vs our ranking.
