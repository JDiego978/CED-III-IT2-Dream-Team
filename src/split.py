"""Train/validation/test split and export of the processed dataset.

The 1,000 balanced comments are split in two stratified steps:
    1. 80/20 -> train+validation (800) / test (200)
    2. 80/20 of the first part -> train (640) / validation (160)
Each class is split separately (so every part is exactly 50/50) and, inside each
class, the split is stratified by emotion combination (so every part keeps the
same emotion profile). The test set is held out for the final evaluation;
hyperparameters are tuned on validation.

Run from the repository root to regenerate ``data/processed/``:

    python -m src.split
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_loader import load_all, load_emotions, load_sentiment_mapping
from src.sampling import BINARY_LABELS, SEED, build_balanced_dataset, emotion_strata

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.2  # fraction of the train+validation part
LABELS = {"negative": 0, "positive": 1}
OUTPUT_COLUMNS = ["comment_id", "text", "clean_text", "sentiment", "label"]
PARTS = ("train", "validation", "test")


def add_label(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with a numeric ``label`` (positive=1, negative=0)."""
    return df.assign(label=df["sentiment"].map(LABELS))


def split_dataset(
    df: pd.DataFrame, test_size: float = TEST_SIZE, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split each class separately, stratified by emotion combination.

    Keeps the exact class balance and the emotion profile in both parts.
    ``df`` must contain the ``sentiment`` and ``emotion_ids`` columns.
    """
    firsts, seconds = [], []
    for label in BINARY_LABELS:
        subset = df[df["sentiment"] == label]
        first, second = train_test_split(
            subset, test_size=test_size, random_state=seed, stratify=emotion_strata(subset)
        )
        firsts.append(first)
        seconds.append(second)
    shuffle = lambda parts: pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    return shuffle(firsts), shuffle(seconds)


def split_train_validation_test(
    df: pd.DataFrame, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Two stratified splits: (train+validation)/test, then train/validation."""
    train_val, test = split_dataset(df, TEST_SIZE, seed)
    train, validation = split_dataset(train_val, VALIDATION_SIZE, seed)
    return train, validation, test


def save_processed(
    parts: dict[str, pd.DataFrame], out_dir: Path = PROCESSED_DIR
) -> None:
    """Write one CSV per part. Tokens are recovered with ``clean_text.split()``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in parts.items():
        frame[OUTPUT_COLUMNS].to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8")


def load_processed(
    out_dir: Path = PROCESSED_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read train, validation and test (empty strings are kept, not NaN)."""
    return tuple(
        pd.read_csv(out_dir / f"{name}.csv", keep_default_na=False) for name in PARTS
    )


def main() -> None:
    balanced = add_label(
        build_balanced_dataset(load_all(), load_emotions(), load_sentiment_mapping())
    )
    train, validation, test = split_train_validation_test(balanced)
    save_processed({"train": train, "validation": validation, "test": test})
    for name, frame in zip(PARTS, (train, validation, test)):
        print(f"{name:<10} {len(frame):>4} {frame['sentiment'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
