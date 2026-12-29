# Settlement Guard: T+1 Settlement Risk Predictor

Flags trades that may miss their settlement deadline, ranks the ops review queue, and shows why each trade looks risky.

**Live demo:** https://settlement-guard.streamlit.app (it sleeps when idle, so the first load can be slow)

> **All trade data is SYNTHETIC** (made by code, seed 42). No real bank, exchange or client data is used.
> The results show how the method behaves on made-up data. They do not show real-world performance.

![Review queue](docs/images/dashboard.png)
![Rules assistant](docs/images/assistant.png)

## The problem in plain words
- **Trade:** someone buys or sells shares.
- **T+1 settlement:** the shares and money must actually move on the next working day.
- **Failed trade (in this project):** a required step was late or never done.

An ops team cannot check every trade at once. This project asks: **which one should they check first?**

| Deadline on T+1 used here | Time |
|---|---|
| Custodian (a bank that holds a big client's shares) confirms the trade | 07:30 |
| Seller's shares are ready | 10:30 |
| Buyer's money is ready | 10:30 |
| Delivery details matched (our assumption, not a market rule) | 10:30 |

NSE Clearing asks for money and shares by 10:30. SEBI's schedule shows 11:00 as the outer limit. Sources are listed in [`docs/rules_register.md`](docs/rules_register.md).

## What is inside
| Part | What it does |
|---|---|
| Synthetic data | 60,000 trades with their step-by-step history, 2.92% fail |
| XGBoost, LightGBM, logistic regression | Predict failure from what is known at a fixed time |
| LSTM | A neural network that reads the trade's steps in order |
| Time-to-failure model | Estimates which deadline will be missed first |
| SHAP | Shows which inputs pushed a trade's score up or down |
| Simulation | Compares review orders |
| Rules assistant | Answers questions from SEBI/NSE documents and cites pages |
| Streamlit app | Review queue, reasons, simulation and assistant |

## Results (synthetic data, test period 13 Oct to 19 Dec 2025 in the made-up calendar)

**Risk score made at 21:00 on the trade day.** PR-AUC measures how well failures are ranked near the top. Higher is better, and random guessing scores about 0.03.

| Method | PR-AUC |
|---|---|
| Simple rule (count unfinished steps) | 0.386 |
| Logistic regression | 0.486 |
| XGBoost (used in the app) | 0.491 |
| LSTM | 0.495 |
| LightGBM | 0.496 |

The models clearly beat the simple rule, but are very close to each other. A complex model was not needed here.

**Review order: share of failing trades reached before their deadline** (15 minutes per review, start 05:30)

| Load, 1 reviewer | First come, first served | Deadline rule | Our order |
|---|---|---|---|
| Normal | 83.7% | 93.8% | 94.7% |
| 1.5x busy | 74.6% | 87.7% | 87.5% |
| 2x busy | 66.3% | 80.3% | 79.4% |

**Honest reading:** most of the gain comes from simply sorting by deadline. Our order is slightly ahead on a normal day and slightly behind on busy days.

**Time-to-failure model:** named the first missed deadline correctly for 97.5% of failed trades, against 96.1% for a simple rule.

**Rules assistant:** on 15 test questions, search found the right page for 13 of 13 and answers passed the automatic check 15 of 15 (Gemini). This is **not** an accuracy figure: the same questions were used for tuning, the check is loose, and answers can change between runs.

## Run it (Windows)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m streamlit run app/streamlit_app.py
```
The app creates the synthetic data on its first start.

### Rebuild the results
```bash
python -m src.data_gen.generate_trades
python -m src.features.build_features
python -m src.features.snapshot_features
python -m src.models.train_baseline
python -m src.models.bootstrap_ci
python -m src.models.train_snapshot
python -m src.models.run_day7
python -m src.models.run_day8
python -m src.models.run_day9
python -m src.models.compare_day9
python -m src.models.run_day10
python -m src.simulation.run_day11
python -m pytest -q
```
Scores can differ slightly (about 0.02 PR-AUC for XGBoost) with different library versions.

### Rules assistant: choose one AI
**Local (Ollama):**
```bash
ollama pull qwen3.5:4b
ollama pull nomic-embed-text
```

**Online (Gemini free tier):** create `.streamlit/secrets.toml` with `GEMINI_API_KEY = "your-key"`. Never commit this file. On Streamlit Community Cloud, add the same line under the app's Secrets.

Without either one, the assistant shows matching passages only.

## Limits
- Synthetic data: the causes of failure are rules we wrote, so the models partly learn our own rules back.
- The 3% fail rate, delay sizes and 15-minute review time are our assumptions.
- Exchange holidays, direct pay-out to client accounts and the internal-shortage auction are not modelled.
- Netting of funds for foreign investors (SEBI circular of April 2026, due by 31 Dec 2026) is not modelled.
- The risk score is made at 21:00 and does not update in the morning.
- Rules change. Check the original circular before relying on any timing.

## Folders
| Folder | What is inside |
|---|---|
| `src/` | data generator, features, models, SHAP, assistant, simulation, dashboard logic |
| `app/` | Streamlit pages |
| `data/circulars/` | the documents the assistant reads |
| `reports/` | saved results |
| `scripts/` | assistant test questions and scoring |
| `tests/` | 52 pytest checks |
| `docs/` | rules register, data design, notes |
