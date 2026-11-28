"""Training routines and hyperparameter tuning for sentiment classification models.

Uses Keras 3 with the PyTorch backend, sharing preprocessing from ``src.sequences``
and metrics from ``src.evaluate``.
"""

import argparse
import itertools
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("KERAS_BACKEND", "torch")

import keras
from keras.callbacks import EarlyStopping

from src.evaluate import compute_metrics, save_metrics, to_labels
from src.models import build_dense, build_lstm, build_simple_rnn
from src.sequences import prepare_sequences

MODELS_DIR = Path(__file__).resolve().parent.parent / "outputs" / "saved_models"
DEFAULT_SEED = 42

MODEL_BUILDERS = {
    "dense": build_dense,
    "simple_rnn": build_simple_rnn,
    "lstm": build_lstm,
}
MODEL_ALIASES = {
    "rnn": "simple_rnn",
}


def resolve_model_name(model_type: str) -> str:
    """Normalize aliases (e.g. ``rnn`` -> ``simple_rnn``) and validate the model name."""
    canonical = MODEL_ALIASES.get(model_type, model_type)
    if canonical not in MODEL_BUILDERS:
        valid = sorted([*MODEL_BUILDERS.keys(), *MODEL_ALIASES.keys()])
        raise ValueError(f"Unknown model type '{model_type}'. Choose from {valid}.")
    return canonical


def get_model_builder(model_type: str):
    """Return the model constructor for the requested type."""
    return MODEL_BUILDERS[resolve_model_name(model_type)]


def _fit_single_run(
    model_name: str,
    data: dict,
    embedding_dim: int = 32,
    hidden_units: int = 32,
    dropout: float = 0.3,
    learning_rate: float = 0.001,
    batch_size: int = 32,
    epochs: int = 30,
    patience: int = 4,
    seed: int = DEFAULT_SEED,
    verbose: int = 1,
) -> tuple[Any, Any]:
    """Build and train one model instance with early stopping."""
    keras.utils.set_random_seed(seed)
    builder = MODEL_BUILDERS[model_name]
    model = builder(
        vocab_size=len(data["vocab"]),
        embedding_dim=embedding_dim,
        units=hidden_units,
        dropout=dropout,
        learning_rate=learning_rate,
    )
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
        verbose=verbose,
    )
    history = model.fit(
        data["X_train"],
        data["y_train"],
        validation_data=(data["X_val"], data["y_val"]),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping],
        verbose=verbose,
    )
    return model, history


def _evaluate_split(model, X, y) -> dict[str, float]:
    """Predict binary labels and compute project metrics for one data split."""
    y_pred = to_labels(model.predict(X, verbose=0))
    return compute_metrics(y, y_pred)