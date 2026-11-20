"""Sentiment assignment and balanced sampling for GoEmotions.

Pipeline:
    1. Map each emotion id to a sentiment group (positive / negative / ambiguous / neutral).
    2. Label each comment: one group if all its emotions share it, otherwise "mixed".
    3. Drop every copy of a text whose copies received different groups (unreliable label).
    4. Keep only positive and negative comments.
    5. Preprocess the text and drop comments that end up empty.
    6. Remove duplicates of the model input (same ``clean_text``): keep one copy, or none
       if the copies are both positive and negative.
    7. Sample a balanced dataset (500 positive + 500 negative) with a fixed seed,
       stratified by emotion combination inside each class.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing import preprocess_dataframe

SEED = 42
SAMPLES_PER_CLASS = 500
NEUTRAL = "neutral"
MIXED = "mixed"
BINARY_LABELS = ("positive", "negative")
MIN_STRATUM_SIZE = 10  # rarer emotion combinations are grouped together
OTHER_STRATUM = "other"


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


def comparison_key(texts: pd.Series) -> pd.Series:
    """Text lowercased with whitespace collapsed, to compare copies of a comment."""
    return texts.str.lower().str.split().str.join(" ")


def drop_conflicting_texts(df: pd.DataFrame) -> pd.DataFrame:
    """Drop every copy of a text whose copies were labeled with different groups.

    Must run on all groups (before ``keep_binary``): a text that is positive in one
    row and neutral in another has an unreliable label even if only one copy is binary.
    """
    key = comparison_key(df["text"])
    groups_per_text = df.groupby(key)["sentiment"].transform("nunique")
    return df[groups_per_text == 1].reset_index(drop=True)


def drop_duplicate_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one comment per ``clean_text`` (the input the models see).

    If the same clean text is labeled both positive and negative, all copies are
    dropped because they are contradictory examples.
    """
    labels_per_input = df.groupby("clean_text")["sentiment"].transform("nunique")
    consistent = df[labels_per_input == 1]
    return consistent.drop_duplicates(subset="clean_text", keep="first").reset_index(drop=True)


def drop_empty_comments(df: pd.DataFrame) -> pd.DataFrame:
    """Remove comments with no tokens left after preprocessing."""
    return df[df["tokens"].map(len) > 0].reset_index(drop=True)


def emotion_strata(df: pd.DataFrame) -> pd.Series:
    """Stratum of each comment: its emotion combination, or "other" if it is rare."""
    combos = df["emotion_ids"].map(lambda ids: ",".join(map(str, sorted(ids))))
    counts = combos.map(combos.value_counts())
    strata = combos.where(counts >= MIN_STRATUM_SIZE, OTHER_STRATUM)
    sizes = strata.value_counts()
    # A stratified split needs at least 2 members per stratum: merge a lonely "other".
    return strata.where(strata.map(sizes) >= 2, sizes.idxmax())


def balanced_sample(
    df: pd.DataFrame, n_per_class: int = SAMPLES_PER_CLASS, seed: int = SEED
) -> pd.DataFrame:
    """Sample ``n_per_class`` comments of each label and shuffle the result.

    Inside each class the sample is stratified by emotion combination, so it keeps
    the emotion profile of the candidate pool (simple random sampling can drift
    several percentage points depending on the seed).
    """
    parts = []
    for label in BINARY_LABELS:
        available = df[df["sentiment"] == label]
        if len(available) <= n_per_class:
            raise ValueError(
                f"Only {len(available)} '{label}' comments, need more than {n_per_class}."
            )
        chosen, _ = train_test_split(
            available,
            train_size=n_per_class,
            random_state=seed,
            stratify=emotion_strata(available),
        )
        parts.append(chosen)
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def simple_random_sample(
    df: pd.DataFrame, n_per_class: int = SAMPLES_PER_CLASS, seed: int = SEED
) -> pd.DataFrame:
    """Unstratified alternative, kept only to compare against in the EDA."""
    parts = [
        df[df["sentiment"] == label].sample(n=n_per_class, random_state=seed)
        for label in BINARY_LABELS
    ]
    return pd.concat(parts).reset_index(drop=True)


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
    return balanced_sample(build_candidate_pool(df, emotions, mapping), n_per_class, seed)


def build_candidate_pool(
    df: pd.DataFrame, emotions: list[str], mapping: dict[str, list[str]]
) -> pd.DataFrame:
    """Steps 1-6: all reliable, unique, non-empty positive/negative comments."""
    labeled = add_sentiment(df, build_id_to_group(emotions, mapping))
    binary = keep_binary(drop_conflicting_texts(labeled))
    non_empty = drop_empty_comments(preprocess_dataframe(binary))
    return drop_duplicate_inputs(non_empty)
