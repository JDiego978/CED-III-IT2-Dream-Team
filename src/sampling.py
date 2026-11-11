"""Sentiment assignment and balanced sampling for GoEmotions.

Pipeline:
    1. Map each emotion id to a sentiment group (positive / negative / ambiguous / neutral).
    2. Label each comment: one group if all its emotions share it, otherwise "mixed".
    3. Keep only positive and negative comments, remove duplicated texts.
    4. Preprocess the text and drop comments that end up empty.
    5. Sample a balanced dataset (500 positive + 500 negative) with a fixed seed.
"""

import pandas as pd

from src.preprocessing import preprocess_dataframe

SEED = 42
SAMPLES_PER_CLASS = 500
NEUTRAL = "neutral"
MIXED = "mixed"
BINARY_LABELS = ("positive", "negative")


def build_id_to_group(
    emotions: list[str], mapping: dict[str, list[str]]
) -> dict[int, str]:
    """Return {emotion id: group}. Emotions absent from the mapping are neutral."""
    name_to_group = {
        name: group for group, names in mapping.items() for name in names
    }
    return {
        emotion_id: name_to_group.get(name, NEUTRAL)
        for emotion_id, name in enumerate(emotions)
    }


def classify_comment(emotion_ids: list[int], id_to_group: dict[int, str]) -> str:
    """Return the group shared by all emotions of a comment, or "mixed"."""
    groups = {id_to_group[emotion_id] for emotion_id in emotion_ids}
    return groups.pop() if len(groups) == 1 else MIXED


def add_sentiment(df: pd.DataFrame, id_to_group: dict[int, str]) -> pd.DataFrame:
    """Return a copy of ``df`` with a ``sentiment`` column."""
    sentiments = df["emotion_ids"].map(lambda ids: classify_comment(ids, id_to_group))
    return df.assign(sentiment=sentiments)


def keep_binary(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only positive and negative comments."""
    return df[df["sentiment"].isin(BINARY_LABELS)].reset_index(drop=True)


def drop_duplicate_texts(df: pd.DataFrame) -> pd.DataFrame:
    """Remove comments whose text appears more than once, keeping the first."""
    return df.drop_duplicates(subset="text", keep="first").reset_index(drop=True)


def drop_empty_comments(df: pd.DataFrame) -> pd.DataFrame:
    """Remove comments with no tokens left after preprocessing."""
    return df[df["tokens"].map(len) > 0].reset_index(drop=True)


def balanced_sample(
    df: pd.DataFrame, n_per_class: int = SAMPLES_PER_CLASS, seed: int = SEED
) -> pd.DataFrame:
    """Sample ``n_per_class`` comments of each label and shuffle the result."""
    parts = []
    for label in BINARY_LABELS:
        available = df[df["sentiment"] == label]
        if len(available) < n_per_class:
            raise ValueError(
                f"Only {len(available)} '{label}' comments, need {n_per_class}."
            )
        parts.append(available.sample(n=n_per_class, random_state=seed))
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def build_balanced_dataset(
    df: pd.DataFrame,
    emotions: list[str],
    mapping: dict[str, list[str]],
    n_per_class: int = SAMPLES_PER_CLASS,
    seed: int = SEED,
) -> pd.DataFrame:
    """Run the whole pipeline on the full GoEmotions DataFrame.

    Preprocessing happens before sampling so that comments left empty after
    cleaning are discarded without breaking the 500/500 balance.
    """
    id_to_group = build_id_to_group(emotions, mapping)
    labeled = add_sentiment(df, id_to_group)
    candidates = drop_duplicate_texts(keep_binary(labeled))
    processed = drop_empty_comments(preprocess_dataframe(candidates))
    return balanced_sample(processed, n_per_class, seed)
