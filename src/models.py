"""Neural network architectures for sentiment classification."""

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

from keras import models
from keras.layers import (
    LSTM,
    Dense,
    Dropout,
    Embedding,
    GlobalAveragePooling1D,
    Input,
    SimpleRNN,
)
from keras.optimizers import Adam

from src.sequences import MAX_LEN


def _resolve_units(default_units: int, kwargs: dict) -> int:
    """Allow callers to pass ``units`` or ``hidden_units`` uniformly across builders."""
    for key in ("units", "hidden_units"):
        if key in kwargs:
            return kwargs[key]
    return default_units


def _build_classifier(
    name: str,
    vocab_size: int,
    embedding_dim: int,
    core_layers: list,
    dropout: float,
    learning_rate: float,
    max_len: int = MAX_LEN,
):
    """Assemble, compile, and return a sequential binary sentiment classifier."""
    model = models.Sequential(
        [
            Input(shape=(max_len,)),
            Embedding(vocab_size, embedding_dim, mask_zero=True),
            *core_layers,
            Dropout(dropout),
            Dense(1, activation="sigmoid"),
        ],
        name=name,
    )
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_dense(
    vocab_size: int,
    embedding_dim: int = 32,
    hidden_units: int = 32,
    dropout: float = 0.3,
    learning_rate: float = 0.001,
    max_len: int = MAX_LEN,
    **kwargs,
):
    """Build and compile a Dense Neural Network binary classifier with GlobalAveragePooling1D."""
    units = _resolve_units(hidden_units, kwargs)
    return _build_classifier(
        name="dense",
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        core_layers=[GlobalAveragePooling1D(), Dense(units, activation="relu")],
        dropout=dropout,
        learning_rate=learning_rate,
        max_len=max_len,
    )


def build_simple_rnn(
    vocab_size: int,
    embedding_dim: int = 32,
    rnn_units: int = 32,
    dropout: float = 0.3,
    learning_rate: float = 0.001,
    max_len: int = MAX_LEN,
    **kwargs,
):
    """Build and compile a vanilla SimpleRNN binary classifier."""
    units = _resolve_units(rnn_units, kwargs)
    return _build_classifier(
        name="simple_rnn",
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        core_layers=[SimpleRNN(units)],
        dropout=dropout,
        learning_rate=learning_rate,
        max_len=max_len,
    )


def build_lstm(
    vocab_size: int,
    embedding_dim: int = 32,
    lstm_units: int = 32,
    dropout: float = 0.3,
    learning_rate: float = 0.001,
    max_len: int = MAX_LEN,
    **kwargs,
):
    """Build and compile an LSTM binary classifier."""
    units = _resolve_units(lstm_units, kwargs)
    return _build_classifier(
        name="lstm",
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        core_layers=[LSTM(units)],
        dropout=dropout,
        learning_rate=learning_rate,
        max_len=max_len,
    )


BUILDERS = {
    "dense": build_dense,
    "simple_rnn": build_simple_rnn,
    "lstm": build_lstm,
}