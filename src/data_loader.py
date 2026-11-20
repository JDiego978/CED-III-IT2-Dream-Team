"""Loading utilities for the GoEmotions dataset (filtered version).

The raw files live in ``data/raw/``:
    train.tsv, dev.tsv, test.tsv  -> text <TAB> emotion ids (comma separated) <TAB> comment id
    emotions.txt                  -> one emotion name per line, line index = emotion id
    sentiment_mapping.json        -> official mapping emotion -> positive/negative/ambiguous
"""

import json
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
SPLITS = ("train", "dev", "test")
COLUMNS = ("text", "emotion_ids", "comment_id")


def _read_path(filename: str, raw_dir: Path) -> Path:
    path = raw_dir / filename
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the GoEmotions dataset from Kaggle and "
            "place train.tsv, dev.tsv, test.tsv, emotions.txt and "
            "sentiment_mapping.json in data/raw/ (see data/README.md)."
        )
    return path


def load_emotions(raw_dir: Path = RAW_DIR) -> list[str]:
    """Return the emotion names; the list index is the emotion id."""
    path = _read_path("emotions.txt", raw_dir)
    names = [line.strip() for line in path.read_text(encoding="utf-8").strip().splitlines()]
    if not all(names):
        raise ValueError(f"{path} has blank lines; they would shift the emotion ids.")
    return names


def load_sentiment_mapping(raw_dir: Path = RAW_DIR) -> dict[str, list[str]]:
    """Return the official mapping {group: [emotion names]}."""
    path = _read_path("sentiment_mapping.json", raw_dir)
    return json.loads(path.read_text(encoding="utf-8"))


def load_split(split: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load one split as a DataFrame with columns text, emotion_ids, comment_id.

    ``emotion_ids`` is a list of ints (a comment can have several emotions).
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    path = _read_path(f"{split}.tsv", raw_dir)
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=list(COLUMNS),
        dtype={"text": str, "comment_id": str},
        quoting=3,  # QUOTE_NONE: comments may contain quote characters
        keep_default_na=False,
    )
    return df.assign(emotion_ids=df["emotion_ids"].astype(str).map(_parse_ids))


def load_all(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load train, dev and test concatenated, with an extra ``split`` column."""
    frames = [load_split(name, raw_dir).assign(split=name) for name in SPLITS]
    return pd.concat(frames, ignore_index=True)


def _parse_ids(raw: str) -> list[int]:
    return [int(token) for token in raw.split(",")]
