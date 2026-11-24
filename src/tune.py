"""Hyperparameter tuning for the LSTM, using the validation set only."""

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

from keras.utils import set_random_seed

from src.evaluate import compute_metrics, to_labels
from src.models import build_lstm
from src.sequences import prepare_sequences
from src.train import train_model

SEED = 42


def run_trial(lstm_units, batch_size, dropout, min_freq):
    """Train one configuration and return its validation results."""
    data = prepare_sequences(min_freq=min_freq)
    set_random_seed(SEED)
    model = build_lstm(len(data["vocab"]), lstm_units=lstm_units, dropout=dropout)
    history = train_model(model, data, batch_size=batch_size)
    y_pred = to_labels(model.predict(data["X_val"], verbose=0))
    return {
        "lstm_units": lstm_units,
        "batch_size": batch_size,
        "dropout": dropout,
        "min_freq": min_freq,
        "epochs_run": len(history["loss"]),
        "val_loss": min(history["val_loss"]),
        **compute_metrics(data["y_val"], y_pred),
    }
