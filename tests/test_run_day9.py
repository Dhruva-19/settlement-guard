"""Check that events after the photo time never reach the LSTM."""
import pandas as pd

from src.models.run_day9 import build_sequences


def test_future_events_are_hidden():
    trades = pd.DataFrame({
        "trade_id": ["A"],
        "snapshot_ts": pd.to_datetime(["2025-01-01 21:00"]),
    })
    events = pd.DataFrame({
        "trade_id": ["A", "A"],
        "step": ["EXECUTED", "SSI_MATCHED"],
        "deadline_ts": pd.to_datetime([None, "2025-01-02 10:30"]),
        "actual_ts": pd.to_datetime(["2025-01-01 14:00", "2025-01-01 22:00"]),
    })

    sequences, lengths = build_sequences(trades, events, ["EXECUTED", "SSI_MATCHED"])

    assert lengths[0] == 1
    assert sequences[0, 1].sum() == 0
