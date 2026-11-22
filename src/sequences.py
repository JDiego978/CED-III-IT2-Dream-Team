"""Convert preprocessed comments into fixed-length integer sequences.

Every neural model uses this module, so they all receive exactly the same input:

    data = prepare_sequences()
    model.fit(data["X_train"], data["y_train"],
              validation_data=(data["X_val"], data["y_val"]))

Design:
    - Id 0 is padding (ignored with ``mask_zero=True``) and id 1 is the unknown token.
    - The vocabulary is built from the training set only, to avoid data leakage.
    - Tokens seen fewer than ``min_freq`` times in train become unknown, so the
      models also learn what to do with words they have never seen.
    - Sequences are padded at the end up to ``max_len``.
"""

from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np

from src.split import load_processed

PAD_TOKEN = "<PAD>"
OOV_TOKEN = "<OOV>"
PAD_ID = 0
OOV_ID = 1
MIN_FREQ = 2
MAX_LEN = 20  # the longest comment has 17 tokens


def build_vocab(train_texts: Iterable[str], min_freq: int = MIN_FREQ) -> dict[str, int]:
    """Return {token: id}, ordered by descending frequency (ties alphabetically)."""
    counts = Counter(token for text in train_texts for token in text.split())
    frequent = [token for token, count in counts.items() if count >= min_freq]
    ordered = sorted(frequent, key=lambda token: (-counts[token], token))
    first_word_id = OOV_ID + 1
    return {
        PAD_TOKEN: PAD_ID,
        OOV_TOKEN: OOV_ID,
        **{token: index for index, token in enumerate(ordered, start=first_word_id)},
    }


def encode_texts(
    texts: Sequence[str], vocab: dict[str, int], max_len: int = MAX_LEN
) -> np.ndarray:
    """Return an integer matrix of shape (n_texts, max_len)."""
    matrix = np.full((len(texts), max_len), PAD_ID, dtype=np.int32)
    for row, text in enumerate(texts):
        ids = [vocab.get(token, OOV_ID) for token in text.split()[:max_len]]
        matrix[row, : len(ids)] = ids
    return matrix


def prepare_sequences(min_freq: int = MIN_FREQ, max_len: int = MAX_LEN) -> dict:
    """Load the three parts and return their sequences, labels and the vocabulary."""
    train, validation, test = load_processed()
    vocab = build_vocab(train["clean_text"], min_freq)
    encode = lambda part: encode_texts(part["clean_text"].tolist(), vocab, max_len)
    return {
        "X_train": encode(train),
        "y_train": train["label"].to_numpy(),
        "X_val": encode(validation),
        "y_val": validation["label"].to_numpy(),
        "X_test": encode(test),
        "y_test": test["label"].to_numpy(),
        "vocab": vocab,
    }
