"""Figures shared by the model notebooks and the final comparison.

Every function draws on a Matplotlib ``Axes`` (or creates a figure) and returns it, so the
notebooks decide where to save. Models keep the same color in every figure.

    from src.visualize import plot_metric_comparison, save_figure
    ax = plot_metric_comparison(load_all_metrics(), part='test')
    save_figure(ax.figure, 'comparison_01_test_metrics')
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

FIG_DIR = Path(__file__).resolve().parent.parent / "outputs" / "figures"
METRIC_NAMES = ("accuracy", "precision", "recall", "f1", "kappa")
CLASS_NAMES = ("negative", "positive")

# One color per model family, used in every figure (checked in order, by prefix).
MODEL_COLORS = {
    "baseline_most_frequent": "#d9d9d9",
    "baseline_stratified": "#b0b0b0",
    "baseline_uniform": "#7f7f7f",
    "baseline": "#b0b0b0",
    "dense": "#e9c46a",
    "rnn": "#f4a261",
    "lstm": "#e76f51",
    "distilbert": "#2a9d8f",
}
FALLBACK_COLORS = ("#264653", "#8d99ae", "#6d597a", "#b56576")


def model_color(name: str, index: int = 0) -> str:
    """Color of a model: by family prefix (``baseline_stratified`` -> baseline)."""
    for family, color in MODEL_COLORS.items():
        if name.lower().startswith(family):
            return color
    return FALLBACK_COLORS[index % len(FALLBACK_COLORS)]


def save_figure(fig, name: str, fig_dir: Path = FIG_DIR) -> Path:
    """Save ``fig`` as ``outputs/figures/<name>.png``."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    return path


def accuracy_margin(accuracy: float, n: int) -> float:
    """Half-width of the 95% normal-approximation interval of an accuracy on n examples."""
    return 1.96 * np.sqrt(accuracy * (1 - accuracy) / n)


def plot_metric_comparison(
    table: pd.DataFrame,
    part: str = "test",
    metrics=METRIC_NAMES,
    n_examples: int | None = 200,
    ax=None,
):
    """Grouped bars: one group per metric, one bar per model.

    ``table`` has the columns of ``src.evaluate.load_all_metrics`` (model, part, metrics).
    If ``n_examples`` is given, accuracy bars get their 95% interval.
    """
    rows = table[table["part"] == part].set_index("model")
    if ax is None:
        _, ax = plt.subplots(figsize=(max(7, 1.6 * len(metrics) + 0.4 * len(rows)), 3.8))
    width = 0.8 / max(len(rows), 1)
    x = np.arange(len(metrics))
    for k, (model, values) in enumerate(rows.iterrows()):
        offsets = x + (k - (len(rows) - 1) / 2) * width
        heights = values[list(metrics)].astype(float).to_numpy()
        ax.bar(offsets, heights, width, label=model, color=model_color(model, k))
        if n_examples and "accuracy" in metrics:
            i = list(metrics).index("accuracy")
            ax.errorbar(offsets[i], heights[i], yerr=accuracy_margin(heights[i], n_examples),
                        color="black", capsize=2, lw=0.8)
    ax.axhline(0.5, color="grey", lw=0.6, ls=":")
    ax.set(xticks=x, xticklabels=list(metrics), ylim=(min(0, rows[list(metrics)].min().min()), 1),
           title=f"Metrics on {part}")
    ax.legend(fontsize=8, ncol=2, loc="upper left", bbox_to_anchor=(1.01, 1))
    return ax


def plot_train_test_gap(table: pd.DataFrame, metric: str = "accuracy", ax=None):
    """Train vs test value of ``metric`` per model: the gap shows overfitting."""
    pivot = table.pivot_table(index="model", columns="part", values=metric)
    pivot = pivot.reindex(columns=[c for c in ("train", "validation", "test") if c in pivot])
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 0.45 * len(pivot) + 1.2))
    y = np.arange(len(pivot))
    for k, (model, row) in enumerate(pivot.iterrows()):
        ax.plot([row.get("test"), row.get("train")], [k, k], color="lightgrey", lw=3, zorder=1)
    markers = {"train": ("o", "#264653"), "validation": ("s", "#8d99ae"), "test": ("D", "#e76f51")}
    for part, (marker, color) in markers.items():
        if part in pivot:
            ax.scatter(pivot[part], y, marker=marker, color=color, label=part, zorder=2)
    ax.set(yticks=y, yticklabels=pivot.index, xlabel=metric, xlim=(0.3, 1.02),
           title=f"{metric}: train vs test")
    ax.legend(fontsize=8, loc="lower left")
    return ax


def plot_confusion_matrices(predictions: dict, ncols: int = 3):
    """One confusion matrix per model. ``predictions`` maps name -> (y_true, y_pred)."""
    n = len(predictions)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.1 * nrows), squeeze=False)
    for ax, (name, (y_true, y_pred)) in zip(axes.flat, predictions.items()):
        matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=len(y_true) / 2)
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, value, ha="center", va="center", fontsize=12,
                    color="white" if value > len(y_true) / 4 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
               xlabel="predicted", ylabel="true", title=name)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def plot_training_curves(histories: dict, metric: str = "loss", ax=None):
    """Train (solid) and validation (dashed) curves per model.

    ``histories`` maps name -> DataFrame (or dict of lists) with ``epoch``,
    ``train_<metric>`` and ``val_<metric>`` columns, e.g. a Keras ``history.history``
    converted with ``pd.DataFrame(h.history).rename(columns={'loss': 'train_loss'})``.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3.6))
    for k, (name, history) in enumerate(histories.items()):
        frame = pd.DataFrame(history)
        epochs = frame["epoch"] if "epoch" in frame else np.arange(1, len(frame) + 1)
        color = model_color(name, k)
        ax.plot(epochs, frame[f"train_{metric}"], color=color, label=f"{name} train")
        if f"val_{metric}" in frame:
            ax.plot(epochs, frame[f"val_{metric}"], color=color, ls="--", label=f"{name} val")
    ax.set(xlabel="epoch", ylabel=metric, title=f"Training curves ({metric})")
    ax.legend(fontsize=7, ncol=2)
    return ax


def plot_complexity(complexity: pd.DataFrame, score: str = "f1", ax=None):
    """Parameters (log scale) vs test score, bubble size = training time.

    ``complexity`` needs the columns model, parameters, train_seconds and ``score``.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 4))
    sizes = 40 + 300 * complexity["train_seconds"] / complexity["train_seconds"].max()
    for k, row in enumerate(complexity.itertuples()):
        ax.scatter(row.parameters, getattr(row, score), s=sizes.iloc[k], alpha=0.8,
                   color=model_color(row.model, k), edgecolor="black", lw=0.5)
        ax.annotate(f"{row.model}\n{row.train_seconds:.0f} s", (row.parameters, getattr(row, score)),
                    textcoords="offset points", xytext=(8, -4), fontsize=8)
    ax.set(xscale="log", xlabel="trainable parameters (log scale)", ylabel=f"test {score}",
           title="Performance vs model size (bubble = training time)")
    return ax


def plot_token_weights(tokens, weights, ax=None, title: str = "", cmap: str = "Reds",
                       diverging: bool = False, annotate: bool = True,
                       min_limit: float = 0.1):
    """Tokens as a row of colored cells: darker = more weight (e.g. attention from [CLS]).

    With ``diverging=True`` the scale is centred on 0 (blue = positive, red = negative),
    for signed scores such as the occlusion effect on P(positive). The scale spans at
    least ``±min_limit``, so a row of near-zero effects stays pale instead of being
    stretched to full color.
    """
    weights = np.asarray(weights, dtype=float)
    if ax is None:
        _, ax = plt.subplots(figsize=(min(0.55 * len(tokens) + 1, 16), 1.1))
    if diverging:
        limit = max(np.abs(weights).max(), min_limit)
        cmap, vmin, vmax = "RdBu", -limit, limit
    else:
        vmin, vmax = 0, max(weights.max(), 1e-9)
    ax.imshow(weights[None, :], cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
    if annotate:
        for i, value in enumerate(weights):
            strong = abs(value) > 0.6 * max(abs(vmin), vmax)
            ax.text(i, 0, f"{value:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if strong else "black")
    ax.set_xticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=60, ha="right", fontsize=9)
    ax.set_yticks([])
    ax.set_title(title, fontsize=9, loc="left")
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax
