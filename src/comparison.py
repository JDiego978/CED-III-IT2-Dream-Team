"""Cross-model comparison: test predictions, complexity and paired significance tests.

Every model saves two small files next to its ``<model>_metrics.csv`` (written with
``src.evaluate.save_metrics``), so the comparison notebook can read them all:

    from src.comparison import save_predictions, save_complexity
    save_predictions("lstm", test["comment_id"], y_test, probs)          # P(positive)
    save_complexity("lstm", parameters=model.count_params(), train_seconds=elapsed,
                    epochs=12, inference_seconds=test_seconds, n_test=len(test))

Files written in ``outputs/metrics/``:
    <model>_test_predictions.csv   comment_id, label, prob_positive, prediction
    <model>_complexity.json        parameters, train_seconds, epochs, ms per test comment, ...
"""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from src.evaluate import METRICS_DIR, to_labels

PREDICTIONS_SUFFIX = "_test_predictions.csv"
COMPLEXITY_SUFFIX = "_complexity.json"


def save_predictions(model_name: str, comment_ids, labels, probabilities,
                     metrics_dir: Path = METRICS_DIR) -> Path:
    """Write the test predictions of one model (probability of the positive class)."""
    probabilities = np.asarray(probabilities, dtype=float).ravel()
    frame = pd.DataFrame({
        "comment_id": list(comment_ids),
        "label": np.asarray(labels).astype(int),
        "prob_positive": probabilities.round(4),
        "prediction": to_labels(probabilities),
    })
    metrics_dir.mkdir(parents=True, exist_ok=True)
    path = metrics_dir / f"{model_name}{PREDICTIONS_SUFFIX}"
    frame.to_csv(path, index=False)
    return path


def save_complexity(model_name: str, parameters: int, train_seconds: float, epochs: int,
                    inference_seconds: float | None = None, n_test: int = 200,
                    metrics_dir: Path = METRICS_DIR, **extra) -> Path:
    """Write size and cost of one model. ``extra`` keeps anything else worth reporting."""
    info = {
        "model": model_name,
        "parameters": int(parameters),
        "train_seconds": round(float(train_seconds), 1),
        "epochs": int(epochs),
        "test_inference_ms_per_comment": (
            None if inference_seconds is None else round(1000 * inference_seconds / n_test, 2)
        ),
        **extra,
    }
    path = metrics_dir / f"{model_name}{COMPLEXITY_SUFFIX}"
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return path


def load_predictions(metrics_dir: Path = METRICS_DIR) -> dict[str, pd.DataFrame]:
    """{model: predictions DataFrame} for every ``*_test_predictions.csv``, sorted by comment_id."""
    return {
        path.name[: -len(PREDICTIONS_SUFFIX)]: pd.read_csv(path).sort_values("comment_id")
        .reset_index(drop=True)
        for path in sorted(metrics_dir.glob(f"*{PREDICTIONS_SUFFIX}"))
    }


def load_complexity(metrics_dir: Path = METRICS_DIR) -> pd.DataFrame:
    """One row per ``*_complexity.json``."""
    rows = [json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(metrics_dir.glob(f"*{COMPLEXITY_SUFFIX}"))]
    return pd.DataFrame(rows)


def mcnemar_exact(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test on paired predictions of two models over the same examples.

    Only the disagreements matter: ``a_only`` = examples A gets right and B gets wrong,
    ``b_only`` the opposite. Under H0 (same error rate) each disagreement is a fair coin,
    so the p-value is a two-sided binomial test on a_only out of a_only + b_only.
    """
    y_true, pred_a, pred_b = (np.asarray(v).astype(int) for v in (y_true, pred_a, pred_b))
    right_a, right_b = pred_a == y_true, pred_b == y_true
    a_only = int(np.sum(right_a & ~right_b))
    b_only = int(np.sum(~right_a & right_b))
    n = a_only + b_only
    p_value = 1.0 if n == 0 else binomtest(a_only, n, 0.5).pvalue
    return {"a_only_correct": a_only, "b_only_correct": b_only, "p_value": float(p_value)}


def pairwise_mcnemar(predictions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """McNemar test for every pair of models (predictions aligned by comment_id)."""
    rows = []
    for a, b in combinations(predictions, 2):
        merged = predictions[a].merge(predictions[b], on=["comment_id", "label"],
                                      suffixes=("_a", "_b"))
        if len(merged) != len(predictions[a]):
            raise ValueError(f"{a} and {b} were not evaluated on the same test comments.")
        result = mcnemar_exact(merged["label"], merged["prediction_a"], merged["prediction_b"])
        rows.append({
            "model_a": a, "model_b": b,
            "accuracy_a": float(np.mean(merged["prediction_a"] == merged["label"])),
            "accuracy_b": float(np.mean(merged["prediction_b"] == merged["label"])),
            **result,
        })
    table = pd.DataFrame(rows)
    if not table.empty:
        # Holm correction: several pairs are tested at once.
        order = table["p_value"].argsort().to_numpy()
        m = len(table)
        adjusted = np.minimum(1, np.maximum.accumulate(
            table["p_value"].to_numpy()[order] * (m - np.arange(m))))
        table.loc[table.index[order], "p_holm"] = adjusted
    return table
