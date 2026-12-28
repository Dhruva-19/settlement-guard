"""Settlement Guard ops dashboard. ALL DATA IS SYNTHETIC.

Run from the project folder:  streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))          # so "from src..." works under streamlit

import pandas as pd
import streamlit as st

from src.dashboard import queue_view as V
from src.features.build_features import BASE_FEATURES, HISTORY_FEATURES
from src.features.snapshot_features import SNAPSHOT_FEATURES
from src.models import survival_day10 as S
from src.models.shap_explain import get_shap_values
from src.models.train_baseline import fit_models, predict

FEATURES = BASE_FEATURES + HISTORY_FEATURES + SNAPSHOT_FEATURES
TABLE = ROOT / "data/processed/model_table_T_2100.csv"
EVENTS = ROOT / "data/raw/trade_events.csv"
SIM = ROOT / "reports/simulation_day11.csv"


@st.cache_resource(show_spinner="Training the model (first time only)...")
def load():
    table = pd.read_csv(TABLE, parse_dates=["snapshot_ts", "settlement_date"])
    events = pd.read_csv(EVENTS, parse_dates=["actual_ts"])
    train, valid = table[table["split"] == "train"], table[table["split"] == "valid"]
    model = fit_models(train[FEATURES], train["target"], valid[FEATURES], valid["target"])["xgboost"]
    test = table[(table["split"] == "test") & (table["snap_any_open"] == 1)].copy()
    test["score"] = predict(model, test[FEATURES])
    return model, test, S.find_open_steps(test, events)


st.set_page_config(page_title="Settlement Guard", layout="wide")
st.title("Settlement Guard")
st.warning("All trades here are SYNTHETIC (made up by code). No real bank or exchange data.")

if not TABLE.exists() or not EVENTS.exists():
    import subprocess
    with st.spinner("Creating synthetic data (first start only)..."):
        for module in ["src.data_gen.generate_trades", "src.features.build_features",
                       "src.features.snapshot_features"]:
            subprocess.run([sys.executable, "-m", module], cwd=ROOT, check=True)

model, test, open_steps = load()
queue_tab, sim_tab = st.tabs(["Review queue", "Does the order help?"])

with queue_tab:
    left, right = st.columns(2)
    days = sorted(test["settlement_date"].dt.date.unique())
    day = left.selectbox("Settlement day (the day money and shares must move)", days)
    times = list(range(330, 630, 30))

    now = right.select_slider("Time now", options=times, format_func=V.clock)

    day_trades = test[test["settlement_date"].dt.date == day]
    queue = V.build_queue(day_trades, open_steps, now)

    if queue.empty:
        st.info("No open trades left to save at this time. Choose an earlier time.")
    else:
        st.write(f"{len(queue)} trades still open and not yet late. Review from the top.")
        st.dataframe(queue, hide_index=True, width="stretch",
                     column_config={"Model risk": st.column_config.NumberColumn(format="percent")})
        st.caption("Order = model risk ÷ minutes left. Risk was scored at 21:00 the evening before "
                   "and does not update. Deadlines: custodian 07:30, seller's shares 10:30, "
                   "buyer's money 10:30. The 10:30 limit for delivery details is our assumption.")

        st.subheader("Why is this trade risky?")
        trade_id = st.selectbox("Trade", queue["Trade"])
        X = day_trades[day_trades["trade_id"] == trade_id][FEATURES]
        X_used, values = get_shap_values(model, X)
        st.dataframe(V.plain_reasons(X_used, values), hide_index=True, width="stretch")
        st.caption("These are SHAP values: how hard each input pushed the model's score up or down. "
                   "They explain the model, not the real cause of a failure.")

with sim_tab:
    if not SIM.exists():
        st.info("Run: python -m src.simulation.run_day11")
    else:
        sim = pd.read_csv(SIM)
        left, right = st.columns(2)
        load_x = left.selectbox("Busy level (1 = normal day)", sorted(sim["load"].unique()))
        people = right.selectbox("Reviewers", sorted(sim["reviewers"].unique()))
        part = sim[(sim["load"] == load_x) & (sim["reviewers"] == people)]
        share = part.set_index("policy")["reached_in_time"] * 100
        names = {"fcfs": "First come", "deadline_rule": "Deadline rule",
                 "model_time": "Our order", "perfect": "Perfect"}
        chart = pd.DataFrame({"Order": list(names.values()),
                              "Failing trades reached in time (%)": [share[k] for k in names]})
        st.bar_chart(chart, x="Order", y="Failing trades reached in time (%)",
                     horizontal=True, sort=False)
        gap = share["model_time"] - share["deadline_rule"]
        st.write(f"Our order minus the simple deadline rule: {gap:+.1f} points. "
                 "Most of the gain over first come, first served comes from sorting by deadline.")
        st.caption("Simulation on synthetic data. One review = 15 minutes (our guess), start 05:30. "
                   "It does not prove real time saved.")
