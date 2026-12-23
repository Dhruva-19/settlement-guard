"""Checks for the LSTM, using tiny made-up data."""
import numpy as np
from sklearn.metrics import roc_auc_score

from src.models.lstm_day9 import TradeLSTM, predict, train_lstm


def make_order_data(n, seed):
    """Label is 1 only if event A happens before event B. Only order matters."""
    rng = np.random.default_rng(seed)
    events = np.zeros((n, 6, 2), dtype=np.float32)
    lengths = np.full(n, 4)
    static = np.zeros((n, 1), dtype=np.float32)
    labels = np.zeros(n, dtype=np.float32)

    for i in range(n):
        first, second = rng.choice(4, size=2, replace=False)
        events[i, first, 0] = 1   # event A
        events[i, second, 1] = 1  # event B
        if first < second:
            labels[i] = 1

    return events, lengths, static, labels


def test_lstm_learns_event_order():
    train = make_order_data(1500, seed=1)
    valid = make_order_data(300, seed=2)
    test = make_order_data(300, seed=3)

    model = train_lstm(train, valid)
    scores = predict(model, test[0], test[1], test[2])

    assert roc_auc_score(test[3], scores) > 0.9


def test_padding_does_not_change_score():
    model = TradeLSTM(n_event_features=2, n_static_features=1)
    events, lengths, static, _ = make_order_data(5, seed=4)
    changed = events.copy()
    changed[:, 4:, :] = 99  # rubbish in the padding rows

    before = predict(model, events, lengths, static)
    after = predict(model, changed, lengths, static)

    assert np.allclose(before, after)
