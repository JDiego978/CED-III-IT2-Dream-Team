"""DistilBERT extension: data preparation for fine-tuning a pretrained Transformer.

The Transformer uses the same train / validation / test parts as every other model,
but it reads the **original** ``text`` column, not ``clean_text``:

    - DistilBERT was pretrained on natural English. Stopwords, punctuation and word
      order are context that self-attention uses ("not" next to "bad", "!" after
      "thanks"), so removing them would throw away information the model knows how
      to read.
    - Its WordPiece tokenizer already lowercases (``uncased`` model) and splits rare
      words into known sub-words, so there are no out-of-vocabulary tokens.
    - The masks ``[NAME]`` and ``[RELIGION]`` are kept as they are: the tokenizer
      splits them into ``[``, ``name``, ``]``, pieces with pretrained embeddings.
      Registering them as new tokens would give them random embeddings that 640
      examples are too few to learn.

Typical use:

    tokenizer = load_tokenizer()
    train, validation, test = load_processed()
    loader = make_loader(train, tokenizer, batch_size=16, shuffle=True)
"""

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, DataCollatorWithPadding

MODEL_NAME = "distilbert-base-uncased"
TEXT_COLUMN = "text"
LABEL_COLUMN = "label"
# Comments have ~19 WordPiece tokens on average and at most 42 (train, with [CLS]
# and [SEP]); padding is dynamic per batch, so 64 is only a safety cap that never
# truncates.
MAX_LEN = 64


def load_tokenizer(model_name: str = MODEL_NAME):
    """Return the pretrained WordPiece tokenizer of ``model_name``."""
    return AutoTokenizer.from_pretrained(model_name)


def token_lengths(texts, tokenizer) -> list[int]:
    """Number of WordPiece tokens of each text, including [CLS] and [SEP]."""
    return [len(ids) for ids in tokenizer(list(texts))["input_ids"]]


class CommentDataset(Dataset):
    """Tokenized comments and their 0/1 labels, ready for a DataLoader."""

    def __init__(self, texts, labels, tokenizer, max_len: int = MAX_LEN):
        self.encodings = tokenizer(list(texts), truncation=True, max_length=max_len)
        self.labels = [int(label) for label in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict:
        item = {key: values[index] for key, values in self.encodings.items()}
        item["labels"] = self.labels[index]
        return item


def make_loader(
    df,
    tokenizer,
    batch_size: int = 16,
    shuffle: bool = False,
    seed: int = 42,
    max_len: int = MAX_LEN,
) -> DataLoader:
    """DataLoader over ``df[text]`` / ``df[label]`` with dynamic padding per batch."""
    dataset = CommentDataset(df[TEXT_COLUMN], df[LABEL_COLUMN], tokenizer, max_len)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        collate_fn=DataCollatorWithPadding(tokenizer),
    )
