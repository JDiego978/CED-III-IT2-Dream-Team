"""Text preprocessing for GoEmotions comments.

Steps (in order):
    1. Lowercase and normalize apostrophes.
    2. Expand negative contractions ("don't" -> "do not") so negation survives.
    3. Tokenize with a regex: words only, which drops punctuation and emojis.
       The masks [NAME] and [RELIGION] are kept as single tokens.
    4. Remove stopwords (scikit-learn English list) *except negations*, because
       "not good" and "good" carry opposite sentiment.
"""

import re

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

NEGATIONS = frozenset(
    {"no", "not", "nor", "never", "cannot", "nothing", "none", "nobody", "neither", "nowhere"}
)
STOPWORDS = frozenset(ENGLISH_STOP_WORDS) - NEGATIONS

_TOKEN_PATTERN = re.compile(r"\[name\]|\[religion\]|[a-z]+")
_IRREGULAR_NEGATIVE_CONTRACTIONS = (("can't", "can not"), ("won't", "will not"))
_CLITIC_PATTERN = re.compile(r"'[a-z]+")


def normalize_text(text: str) -> str:
    """Lowercase, unify apostrophes and expand negative contractions."""
    normalized = text.lower().replace("’", "'").replace("‘", "'")
    for contraction, expansion in _IRREGULAR_NEGATIVE_CONTRACTIONS:
        normalized = normalized.replace(contraction, expansion)
    normalized = normalized.replace("n't", " not")
    return _CLITIC_PATTERN.sub("", normalized)


def tokenize(text: str) -> list[str]:
    """Split a normalized text into word tokens (no punctuation)."""
    return _TOKEN_PATTERN.findall(text)


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Drop stopwords but keep negations."""
    return [token for token in tokens if token not in STOPWORDS]


def preprocess(text: str) -> list[str]:
    """Full pipeline: raw comment -> list of clean tokens."""
    return remove_stopwords(tokenize(normalize_text(text)))


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with ``tokens`` (list) and ``clean_text`` (string)."""
    tokens = df["text"].map(preprocess)
    return df.assign(tokens=tokens, clean_text=tokens.map(" ".join))
