"""Training routines and hyperparameter tuning for sentiment classification models.

Uses Keras 3 with PyTorch backend, exactly aligning with the LSTM model (Persona 3).
"""

import argparse
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("KERAS_BACKEND", "torch")

import numpy as np
from keras.callbacks import EarlyStopping

from src.evaluate import compute_metrics, save_metrics, to_labels
from src.models import build_dense, build_lstm, build_simple_rnn
from src.sequences import prepare_sequences

MODELS_DIR = Path(__file__).resolve().parent.parent / "outputs" / "saved_models"


def get_model_builder(model_type: str):
    """Return the model constructor for the requested type."""
    builders = {
        "dense": build_dense,
        "rnn": build_simple_rnn,
        "simple_rnn": build_simple_rnn,
        "lstm": build_lstm,
    }
    if model_type not in builders:
        raise ValueError(
            f"Unknown model type '{model_type}'. Choose from {list(builders.keys())}"
        )
    return builders[model_type]


def train_model(
    model_type: str = "dense",
    embedding_dim: int = 32,
    hidden_units: int = 32,
    dropout: float = 0.3,
    learning_rate: float = 0.001,
    batch_size: int = 32,
    epochs: int = 30,
    patience: int = 4,
    verbose: int = 1,
) -> tuple[Any, dict[str, dict[str, float]], Any]:
    """Train a specified model with early stopping, evaluate on train & val, and save metrics.

    Returns:
        (model, metrics_dict, training_history)
    """
    data = prepare_sequences()
    vocab_size = len(data["vocab"])

    builder = get_model_builder(model_type)
    model = builder(
        vocab_size=vocab_size,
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

    # Evaluate predictions
    y_pred_train = to_labels(model.predict(data["X_train"], verbose=0))
    y_pred_val = to_labels(model.predict(data["X_val"], verbose=0))

    results = {
        "train": compute_metrics(data["y_train"], y_pred_train),
        "validation": compute_metrics(data["y_val"], y_pred_val),
    }

    # Save metrics in outputs/metrics/<model_type>_metrics.csv
    metric_file = save_metrics(model_type, results)
    if verbose:
        print(f"Metrics saved to {metric_file}")
        print(f"Validation Accuracy: {results['validation']['accuracy']:.4f} | F1: {results['validation']['f1']:.4f}")

    # Optionally save weights
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODELS_DIR / f"{model_type}_model.keras")

    return model, results, history


def tune_hyperparameters(
    model_type: str,
    grid: dict[str, list],
    epochs: int = 25,
    patience: int = 3,
) -> list[dict[str, Any]]:
    """Perform a simple grid search over validation set for tuning."""
    import itertools

    data = prepare_sequences()
    vocab_size = len(data["vocab"])
    builder = get_model_builder(model_type)

    keys, values = zip(*grid.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]

    trials = []
    print(f"--- Starting grid search for {model_type} ({len(combinations)} configurations) ---")

    for i, params in enumerate(combinations, 1):
        print(f"\n[Trial {i}/{len(combinations)}] Params: {params}")
        model = builder(
            vocab_size=vocab_size,
            embedding_dim=params.get("embedding_dim", 32),
            units=params.get("hidden_units", params.get("units", 32)),
            dropout=params.get("dropout", 0.3),
            learning_rate=params.get("learning_rate", 0.001),
        )

        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=0,
        )

        model.fit(
            data["X_train"],
            data["y_train"],
            validation_data=(data["X_val"], data["y_val"]),
            epochs=epochs,
            batch_size=params.get("batch_size", 32),
            callbacks=[early_stopping],
            verbose=0,
        )

        y_pred_val = to_labels(model.predict(data["X_val"], verbose=0))
        val_metrics = compute_metrics(data["y_val"], y_pred_val)

        trial_record = {
            "trial": i,
            "params": params,
            "val_accuracy": val_metrics["accuracy"],
            "val_f1": val_metrics["f1"],
            "val_loss": float(val_metrics.get("loss", 0.0)),
        }
        trials.append(trial_record)
        print(f"Result -> Val Accuracy: {val_metrics['accuracy']:.4f}, Val F1: {val_metrics['f1']:.4f}")

    # Sort trials by validation F1-score
    trials.sort(key=lambda t: t["val_f1"], reverse=True)
    print(f"\nBest configuration for {model_type}: {trials[0]}")
    return trials


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train neural models for sentiment analysis")
    parser.add_argument(
        "--model",
        type=str,
        default="dense",
        choices=["dense", "rnn", "simple_rnn", "lstm"],
        help="Architecture to train",
    )
    parser.add_argument("--tune", action="store_true", help="Run hyperparameter search")
    args = parser.parse_args()

    if args.tune:
        param_grid = {
            "embedding_dim": [16, 32],
            "hidden_units": [16, 32],
            "dropout": [0.2, 0.4],
            "learning_rate": [0.001, 0.0005],
        }
        tune_hyperparameters(args.model, param_grid)
    else:
        train_model(args.model)
