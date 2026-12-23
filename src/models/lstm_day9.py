"""Day 9: a small LSTM that reads a trade's events in time order.

All data in this project is SYNTHETIC.
"""
import numpy as np
import torch
from torch import nn
from sklearn.metrics import average_precision_score


class TradeLSTM(nn.Module):
    """LSTM reads the events. Its memory is joined with fixed trade facts."""

    def __init__(self, n_event_features, n_static_features, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(n_event_features, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden + n_static_features, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, events, lengths, static):
        # "packing" tells the LSTM to skip the empty padding rows
        packed = nn.utils.rnn.pack_padded_sequence(
            events, lengths, batch_first=True, enforce_sorted=False
        )
        _, (last_memory, _) = self.lstm(packed)
        joined = torch.cat([last_memory[-1], static], dim=1)
        return self.head(joined).squeeze(1)


def predict(model, events, lengths, static):
    """Return one failure probability for each trade."""
    model.eval()
    with torch.no_grad():
        scores = model(
            torch.tensor(events, dtype=torch.float32),
            torch.tensor(lengths, dtype=torch.int64),
            torch.tensor(static, dtype=torch.float32),
        )
    return torch.sigmoid(scores).numpy()


def train_lstm(train, valid, seed=42, max_epochs=40, patience=5, lr=0.005):
    """train and valid are tuples: (events, lengths, static, labels)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    events, lengths, static, labels = train
    model = TradeLSTM(events.shape[2], static.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_function = nn.BCEWithLogitsLoss()

    best_score = -1.0
    best_weights = None
    bad_epochs = 0

    for epoch in range(max_epochs):
        model.train()
        order = rng.permutation(len(labels))

        for start in range(0, len(order), 128):
            rows = order[start:start + 128]
            output = model(
                torch.tensor(events[rows], dtype=torch.float32),
                torch.tensor(lengths[rows], dtype=torch.int64),
                torch.tensor(static[rows], dtype=torch.float32),
            )
            target = torch.tensor(labels[rows], dtype=torch.float32)
            loss = loss_function(output, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # check on validation days, never on test days
        valid_scores = predict(model, valid[0], valid[1], valid[2])
        score = average_precision_score(valid[3], valid_scores)

        if score > best_score:
            best_score = score
            best_weights = {}
            for name, value in model.state_dict().items():
                best_weights[name] = value.clone()
            bad_epochs = 0
        else:
            bad_epochs = bad_epochs + 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_weights)
    return model
