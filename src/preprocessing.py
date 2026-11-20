"""Text preprocessing for GoEmotions comments.

Steps (in order):
    1. Replace emojis by the token [EMOJI] and text emoticons by [SMILE] (":)", ":D",
       "<3", ...) or [FROWN] (":(", ":/", ...). Emojis appear almost twice as often in
       positive comments, but there are ~190 distinct ones and most are too rare to
       be learned, so they are grouped. Emoticons have a clear polarity of their own
       (":)" is 95% positive, ":(" 78% negative), so they keep it.
    2. Lowercase and normalize apostrophes.
    3. Expand negative contractions ("don't" -> "do not") so negation survives, and
       drop the other clitics ('s, 're, 've, 'll, 'd, 'm). Words between single
       quotes ('great') are kept.
    4. Tokenize with a regex: letters only (accented letters included), which drops
       punctuation and digits. The masks [NAME], [RELIGION], [EMOJI], [SMILE] and
       [FROWN] are kept as single tokens; they appear in lowercase in the output
       because tokenization happens after lowercasing.
    5. Remove stopwords (scikit-learn English list) *except negations*, because
       "not good" and "good" carry opposite sentiment.
"""

import re

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

NEGATIONS = frozenset(
    {"no", "not", "nor", "never", "cannot", "nothing", "none", "nobody", "neither", "nowhere"}
)
STOPWORDS = frozenset(ENGLISH_STOP_WORDS) - NEGATIONS

# Unicode emoji blocks. A run of emojis (including zero-width joiners and variation
# selectors, as in "❤️❤️" or "👩‍❤️‍👩") becomes a single [EMOJI] token.
EMOJI_PATTERN = r"[\U0001F000-\U0001FAFF☀-➿⬀-⯿]"
# Text emoticons such as :) ;( :D :)) <3, preceded by a space (or the start) and followed
# by a space, punctuation or the end, so that "10:30" or "http://" never match.
EMOTICON_PATTERN = r"(?:^|(?<=\s))(?:[:;=][\-']?[)(\]\[DPp/|]+|<3+)(?=[\s.,!?]|$)"
EMOJI_TOKEN = "[EMOJI]"
SMILE_TOKEN = "[SMILE]"
FROWN_TOKEN = "[FROWN]"
_HAPPY_MOUTHS = frozenset(")]DPp3")  # "3" closes "<3"

_EMOJI_RUN = re.compile(f"{EMOJI_PATTERN}(?:[‍️]|{EMOJI_PATTERN})*")
_EMOTICON = re.compile(EMOTICON_PATTERN)
_TOKEN_PATTERN = re.compile(
    r"\[name\]|\[religion\]|\[emoji\]|\[smile\]|\[frown\]|[^\W\d_]+"
)
_IRREGULAR_NEGATIVE_CONTRACTIONS = (
    ("can't", "can not"),
    ("won't", "will not"),
    ("ain't", "is not"),
    ("shan't", "shall not"),
)
_CLITIC_PATTERN = re.compile(r"(?:(?<=[^\W\d_])|(?<=\]))'(?:s|re|ve|ll|d|m)\b")


def _emoticon_token(match: re.Match) -> str:
    mouth = match.group(0)[-1]
    return f" {SMILE_TOKEN if mouth in _HAPPY_MOUTHS else FROWN_TOKEN} "


def replace_symbols(text: str) -> str:
    """Replace each text emoticon by [SMILE]/[FROWN] and each run of emojis by [EMOJI]."""
    with_emoticons = _EMOTICON.sub(_emoticon_token, text)
    return _EMOJI_RUN.sub(f" {EMOJI_TOKEN} ", with_emoticons)


def normalize_text(text: str) -> str:
    """Replace symbols, lowercase, unify apostrophes and expand negative contractions."""
    normalized = replace_symbols(text).lower().replace("’", "'").replace("‘", "'")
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
