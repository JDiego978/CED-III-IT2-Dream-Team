"""Hyperparameter tuning for the LSTM, using the validation set only."""

from itertools import product
from pathlib import Path

import pandas as pd

from src.evaluate import compute_metrics, to_labels
from src.sequences import prepare_sequences
from src.train import _fit_single_run

SEED = 42
PATIENCE = 5  # our early stopping experiment justified 5
LSTM_UNITS = (16, 32, 64)
BATCH_SIZES = (16, 32)
DROPOUTS = (0.3, 0.5)
MIN_FREQS = (1, 2)
RESULTS_PATH = Path(__file__).resolve().parent.parent / "logs" / "lstm_tuning.csv"


def run_trial(lstm_units, batch_size, dropout, min_freq):
    """Train one configuration and return its validation results."""
    data = prepare_sequences(min_freq=min_freq)
    model, history = _fit_single_run(
        "lstm", data, hidden_units=lstm_units, dropout=dropout,
        batch_size=batch_size, patience=PATIENCE, seed=SEED, verbose=0,
    )
    y_pred = to_labels(model.predict(data["X_val"], verbose=0))
    return {
        "lstm_units": lstm_units,
        "batch_size": batch_size,
        "dropout": dropout,
        "min_freq": min_freq,
        "epochs_run": len(history.history["loss"]),
        "val_loss": min(history.history["val_loss"]),
        **compute_metrics(data["y_val"], y_pred),
    }


def search_lstm():
    """Try every combination and return them sorted by validation loss."""
    rows = [run_trial(*combo) for combo in product(LSTM_UNITS, BATCH_SIZES, DROPOUTS, MIN_FREQS)]
    return pd.DataFrame(rows).sort_values("val_loss", ignore_index=True)


if __name__ == "__main__":
    results = search_lstm()
    results.round(3).to_csv(RESULTS_PATH, index=False)
    print(results.head())
