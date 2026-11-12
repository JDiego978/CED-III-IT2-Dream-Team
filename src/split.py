"""Train/test split and export of the processed dataset.

Run from the repository root to regenerate ``data/processed/``:

    python -m src.split
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_loader import load_all, load_emotions, load_sentiment_mapping
from src.sampling import SEED, build_balanced_dataset

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
TEST_SIZE = 0.2
LABELS = {"negative": 0, "positive": 1}
OUTPUT_COLUMNS = ["comment_id", "text", "clean_text", "sentiment", "label"]


def add_label(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with a numeric ``label`` (positive=1, negative=0)."""
    return df.assign(label=df["sentiment"].map(LABELS))


def split_dataset(
    df: pd.DataFrame, test_size: float = TEST_SIZE, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split that keeps the class balance in both parts."""
    train, test = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["sentiment"]
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def save_processed(
    train: pd.DataFrame, test: pd.DataFrame, out_dir: Path = PROCESSED_DIR
) -> None:
    """Write train.csv and test.csv. Tokens are recovered with ``clean_text.split()``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train[OUTPUT_COLUMNS].to_csv(out_dir / "train.csv", index=False, encoding="utf-8")
    test[OUTPUT_COLUMNS].to_csv(out_dir / "test.csv", index=False, encoding="utf-8")


def load_processed(out_dir: Path = PROCESSED_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the saved train/test CSVs (empty strings are kept as empty, not NaN)."""
    read = lambda name: pd.read_csv(out_dir / name, keep_default_na=False)
    return read("train.csv"), read("test.csv")


def main() -> None:
    balanced = add_label(
        build_balanced_dataset(load_all(), load_emotions(), load_sentiment_mapping())
    )
    train, test = split_dataset(balanced)
    save_processed(train, test)
    print(f"train: {len(train)} {train['sentiment'].value_counts().to_dict()}")
    print(f"test:  {len(test)} {test['sentiment'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
