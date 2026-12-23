# Settlement Guard: T+1 Settlement Risk Predictor

Predicts which trades may miss the T+1 settlement cut-off, ranks the ops review queue by urgency,
explains why, and (later) shows in a simulation how much time is saved vs first-come-first-served review.

> **All data is SYNTHETIC (made up by code, seed 42).** No real bank or exchange data is used.
> Cut-off times come from NSE Clearing / SEBI circulars. See `docs/rules_register.md`.

## Setup (Windows, VS Code terminal)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run everything in order (from the project root)
```bash
python -m src.data_gen.generate_trades      # 1. makes data/raw/trades.csv + trade_events.csv   (60,000 trades, 2.88% fail)
python -m src.features.build_features       # 2. Day 5: client history + date split -> data/processed/model_table.csv
python -m src.models.train_baseline         # 3. Day 5: random, logistic, LightGBM, XGBoost -> reports/day5_results.csv
python -m src.models.bootstrap_ci           # 4. Day 5: how much of the score is luck -> reports/day5_bootstrap_ci.csv
python -m src.features.snapshot_features    # 5. Day 6: photos at 3 times -> data/processed/model_table_*.csv
python -m src.models.train_snapshot         # 6. Day 6: do photos help? -> reports/day6_results.csv
python -m pytest -q                         # 19 tests should pass
```

## Folders
| Folder | What is inside |
|---|---|
| `src/config.py` | all settings and rule values, each tagged VERIFIED or ASSUMPTION |
| `src/data_gen/` | synthetic trade generator (Day 4) |
| `src/features/` | `build_features.py` (Day 5), `snapshot_features.py` (Day 6) |
| `src/models/` | `train_baseline.py`, `bootstrap_ci.py` (Day 5), `train_snapshot.py` (Day 6); LSTM and time-to-failure later |
| `src/explain/` | SHAP (Day 7) |
| `src/rag/` | RAG assistant over SEBI/NSE circulars (later) |
| `src/simulation/` | FCFS vs our ranking (later) |
| `app/` | Streamlit dashboard (later) |
| `docs/` | daily summaries, rules register, data design |
| `tests/` | pytest checks (leakage tests, data tests) |
| `data/` | generated files (rebuilt from the seed, not committed) |
