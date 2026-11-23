"""Neural network architectures for sentiment classification."""

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

from keras import models
from keras.layers import LSTM, Dense, Dropout, Embedding, Input

from src.sequences import MAX_LEN


def build_lstm(vocab_size, embedding_dim=32, lstm_units=32, dropout=0.3):
    """Build and compile an LSTM binary classifier."""
    model = models.Sequential(
        [
            Input(shape=(MAX_LEN,)),
            Embedding(vocab_size, embedding_dim, mask_zero=True),
            LSTM(lstm_units),
            Dropout(dropout),
            Dense(1, activation="sigmoid"),
        ],
        name="lstm",
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model
