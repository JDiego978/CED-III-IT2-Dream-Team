"""Evaluation metrics shared by every model in the project.

All models are compared with the same definitions (positive class = 1):
accuracy, precision, recall, F1-score and Cohen's kappa.

Typical use with a Keras model:

    y_pred = to_labels(model.predict(X_val))
    results = {"validation": compute_metrics(y_val, y_pred)}
    save_metrics("lstm", results)
    table = load_all_metrics()
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
)

METRICS_DIR = Path(__file__).resolve().parent.parent / "outputs" / "metrics"
METRIC_NAMES = ("accuracy", "precision", "recall", "f1", "kappa")
COLUMNS = ("model", "part", *METRIC_NAMES)
PARTS = ("train", "validation", "test")
BASELINE_NAME = "baseline"  # its file belongs to the baseline notebook
DECIMALS = 3


def to_labels(probabilities, threshold: float = 0.5) -> np.ndarray:
    """Convert predicted probabilities of the positive class into 0/1 labels."""
    return (np.asarray(probabilities).ravel() >= threshold).astype(int)


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    """Return accuracy, precision, recall, F1 and kappa (positive class = 1)."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
    }


def save_metrics(
    model_name: str,
    results: dict[str, dict[str, float]],
    metrics_dir: Path = METRICS_DIR,
) -> Path:
    """Write ``<model_name>_metrics.csv`` with one row per data part.

    ``results`` maps a part (train, validation, test) to its metrics.
    """
    if model_name == BASELINE_NAME:
        raise ValueError(f"'{BASELINE_NAME}' is reserved for the baseline notebook's file.")
    invalid_parts = set(results) - set(PARTS)
    if invalid_parts:
        raise ValueError(f"Unknown parts {sorted(invalid_parts)}; expected {PARTS}.")

    rows = [{"model": model_name, "part": part, **results[part]} for part in PARTS if part in results]
    frame = pd.DataFrame(rows, columns=list(COLUMNS)).round(DECIMALS)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    path = metrics_dir / f"{model_name}_metrics.csv"
    frame.to_csv(path, index=False, encoding="utf-8")
    return path


def load_all_metrics(metrics_dir: Path = METRICS_DIR) -> pd.DataFrame:
    """Combine every ``*_metrics.csv`` into one table with the columns in ``COLUMNS``.

    Baseline rows use a ``strategy`` column, so they are named ``baseline_<strategy>``.
    """
    frames = [_read_metrics(path) for path in sorted(metrics_dir.glob("*_metrics.csv"))]
    if not frames:
        return pd.DataFrame(columns=list(COLUMNS))
    return pd.concat(frames, ignore_index=True)[list(COLUMNS)]


def _read_metrics(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "strategy" in frame.columns:
        return frame.assign(model=f"{BASELINE_NAME}_" + frame["strategy"])
    return frame
