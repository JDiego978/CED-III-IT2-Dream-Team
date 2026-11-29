"""DistilBERT extension: data preparation, fine-tuning and prediction.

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
    model = load_model(seed=42)
    run = fine_tune(model, make_loader(train, tokenizer, 16, shuffle=True),
                    make_loader(validation, tokenizer, 32), epochs=3, learning_rate=3e-5)
    probs, _ = predict_proba(model, make_loader(test, tokenizer, 32))

Training choices: every layer is fine-tuned (not only the head) with AdamW,
weight decay 0.01 (not on biases / LayerNorm), 10% linear warm-up then linear
decay, gradient clipping at 1.0 and mixed precision on GPU.
"""

import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from src.evaluate import compute_metrics, to_labels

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


# --------------------------------------------------------------------------- #
# Fine-tuning and prediction
# --------------------------------------------------------------------------- #

def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch so a run can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(model_name: str = MODEL_NAME, seed: int = 42):
    """Pretrained DistilBERT body + a new 2-class head (seeded initialization)."""
    set_seed(seed)
    return AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)


def count_parameters(model) -> dict[str, int]:
    """Total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


@torch.no_grad()
def predict_proba(model, loader: DataLoader, device=None) -> tuple[np.ndarray, float]:
    """Probability of the positive class for each example, and the mean loss."""
    device = device or get_device()
    model.to(device).eval()
    probs, losses = [], []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        output = model(**batch)
        losses.append(output.loss.item() * len(batch["labels"]))
        probs.append(torch.softmax(output.logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(probs), float(np.sum(losses) / len(loader.dataset))


def fine_tune(
    model,
    train_loader: DataLoader,
    val_loader: DataLoader | None = None,
    epochs: int = 3,
    learning_rate: float = 3e-5,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    stop_after: int | None = None,
    device=None,
    verbose: bool = True,
) -> dict:
    """Fine-tune every layer with AdamW and a linear warm-up/decay schedule.

    The schedule is laid out over ``epochs`` epochs. After each epoch the model is
    evaluated on ``val_loader`` (if given), so one run gives the validation curve
    for 1..``epochs`` epochs. ``stop_after=k`` stops after epoch k *on the same
    schedule*, which reproduces exactly the model measured at epoch k of that curve.
    Returns the per-epoch ``history`` and the training time in seconds.
    """
    device = device or get_device()
    model.to(device)
    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
         "weight_decay": weight_decay},
        {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=learning_rate)
    total_steps = epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(warmup_ratio * total_steps), total_steps
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, start = [], time.perf_counter()
    for epoch in range(1, (stop_after or epochs) + 1):
        model.train()
        running = 0.0
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            with torch.autocast(device.type, enabled=use_amp):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item() * len(batch["labels"])
        record = {"epoch": epoch, "train_loss": running / len(train_loader.dataset)}
        if val_loader is not None:
            probs, val_loss = predict_proba(model, val_loader, device)
            record.update(val_loss=val_loss, **{
                f"val_{name}": value
                for name, value in compute_metrics(val_loader.dataset.labels, to_labels(probs)).items()
            })
        history.append(record)
        if verbose:
            print(", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                            for k, v in record.items()))
    return {"history": history, "train_seconds": time.perf_counter() - start}


# --------------------------------------------------------------------------- #
# Interpretability
# --------------------------------------------------------------------------- #

def load_finetuned(model_dir):
    """Load a saved fine-tuned model with "eager" attention, which can return the
    attention weights (the default fused kernel does not)."""
    return AutoModelForSequenceClassification.from_pretrained(
        model_dir, attn_implementation="eager"
    )


@torch.no_grad()
def positive_probability(model, tokenizer, texts, device=None) -> np.ndarray:
    """P(positive) for a list of raw texts."""
    device = device or get_device()
    model.to(device).eval()
    batch = tokenizer(list(texts), padding=True, truncation=True, max_length=MAX_LEN,
                      return_tensors="pt").to(device)
    return torch.softmax(model(**batch).logits.float(), dim=-1)[:, 1].cpu().numpy()


@torch.no_grad()
def attention_rollout(model, tokenizer, text: str, device=None) -> dict:
    """Attention paid by [CLS] (the token the classifier reads) to every token.

    Returns the WordPiece ``tokens``, the raw attention of [CLS] in the last layer
    (``last_layer``, mean over heads) and the **attention rollout** (Abnar & Zuidema,
    2020): heads are averaged, the residual connection is added as an identity
    matrix, rows are renormalised and the layers are multiplied, so the result
    tracks how much each input token flows into [CLS] through all 6 layers.
    """
    device = device or get_device()
    model.to(device).eval()
    encoded = tokenizer(text, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
    output = model(**encoded, output_attentions=True)
    layers = [layer[0].mean(dim=0).float().cpu().numpy() for layer in output.attentions]
    n = layers[0].shape[0]
    rollout = np.eye(n)
    for attention in layers:
        mixed = 0.5 * attention + 0.5 * np.eye(n)
        mixed /= mixed.sum(axis=-1, keepdims=True)
        rollout = mixed @ rollout
    return {
        "tokens": tokenizer.convert_ids_to_tokens(encoded["input_ids"][0]),
        "last_layer": layers[-1][0],
        "rollout": rollout[0],
        "prob_positive": float(torch.softmax(output.logits.float(), dim=-1)[0, 1]),
    }


def word_occlusion(model, tokenizer, text: str, device=None):
    """Effect of deleting each word on P(positive).

    ``effect > 0``: the word pushes the prediction towards positive (removing it lowers
    P(positive)); ``effect < 0``: it pushes towards negative. Unlike attention this
    measures the output directly, and it works for any model that takes text.
    """
    import pandas as pd

    words = text.split()
    variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    probs = positive_probability(model, tokenizer, [text] + variants, device)
    return pd.DataFrame({"word": words, "effect": probs[0] - probs[1:]})
