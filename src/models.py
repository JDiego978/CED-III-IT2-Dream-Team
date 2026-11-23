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

from src.sequences import MAX_LEN


def build_dense(
    vocab_size: int,
    embedding_dim: int = 32,
    hidden_units: int = 32,
    dropout: float = 0.3,
    learning_rate: float = 0.001,
    **kwargs,
):
    """Build and compile a Dense Neural Network binary classifier with GlobalAveragePooling1D."""
    from keras.optimizers import Adam

    units = kwargs.get("units", hidden_units)
    model = models.Sequential(
        [
            Input(shape=(MAX_LEN,)),
            Embedding(vocab_size, embedding_dim, mask_zero=True),
            GlobalAveragePooling1D(),
            Dense(units, activation="relu"),
            Dropout(dropout),
            Dense(1, activation="sigmoid"),
        ],
        name="dense",
    )
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_simple_rnn(
    vocab_size: int,
    embedding_dim: int = 32,
    rnn_units: int = 32,
    dropout: float = 0.3,
    learning_rate: float = 0.001,
    **kwargs,
):
    """Build and compile a vanilla SimpleRNN binary classifier."""
    from keras.optimizers import Adam

    units = kwargs.get("units", kwargs.get("hidden_units", rnn_units))
    model = models.Sequential(
        [
            Input(shape=(MAX_LEN,)),
            Embedding(vocab_size, embedding_dim, mask_zero=True),
            SimpleRNN(units),
            Dropout(dropout),
            Dense(1, activation="sigmoid"),
        ],
        name="simple_rnn",
    )
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_lstm(
    vocab_size: int,
    embedding_dim: int = 32,
    lstm_units: int = 32,
    dropout: float = 0.3,
    learning_rate: float = 0.001,
    **kwargs,
):
    """Build and compile an LSTM binary classifier."""
    from keras.optimizers import Adam

    units = kwargs.get("units", kwargs.get("hidden_units", lstm_units))
    model = models.Sequential(
        [
            Input(shape=(MAX_LEN,)),
            Embedding(vocab_size, embedding_dim, mask_zero=True),
            LSTM(units),
            Dropout(dropout),
            Dense(1, activation="sigmoid"),
        ],
        name="lstm",
    )
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model
