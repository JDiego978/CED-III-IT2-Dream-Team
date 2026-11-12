# Data

## Source

**GoEmotions**, a corpus of English Reddit comments created by Google Research, downloaded from
[Kaggle](https://www.kaggle.com/datasets/debarshichanda/goemotions).

> Demszky, D., Movshovitz-Attias, D., Ko, J., Cowen, A., Nemade, G., & Ravi, S. (2020).
> *GoEmotions: A Dataset of Fine-Grained Emotions*. ACL 2020, pp. 4040–4054.
> DOI: 10.18653/v1/2020.acl-main.372 — [arXiv:2005.00547](https://arxiv.org/abs/2005.00547)

We use the **filtered version** provided by the authors (at least 2 raters agreed on the label):
54,263 comments (43,410 train, 5,426 dev, 5,427 test). Person names and religion terms are masked
with `[NAME]` and `[RELIGION]`.

## `raw/`

Original files, unmodified:

| File | Content |
|------|---------|
| `train.tsv`, `dev.tsv`, `test.tsv` | No header. Columns: comment text, emotion ids (comma separated), comment id |
| `emotions.txt` | The 27 emotions plus `neutral`; the line number is the emotion id (0–27) |
| `sentiment_mapping.json` | Official mapping of emotions to `positive`, `negative` and `ambiguous` |

## Building the binary dataset

Implemented in `src/sampling.py`.

1. Map every emotion id to its group with the official mapping (`neutral` is not in the mapping).
2. A comment gets a single sentiment only if **all** its emotions belong to the same group;
   otherwise it is `mixed`. Counts over the 54,263 comments, matching the assignment:

   | positive | negative | ambiguous | neutral | mixed |
   |---------:|---------:|----------:|--------:|------:|
   | 19,020 | 10,217 | 4,805 | 16,021 | 4,200 |

3. Keep only `positive` and `negative` (29,237 comments).
4. Remove duplicated texts (exact match, first occurrence kept): 29,059 comments left.
5. Preprocess the text (below) and discard comments left with no tokens.
6. Randomly sample **500 positive + 500 negative** comments with a fixed seed (`SEED = 42`).

## Preprocessing

Implemented in `src/preprocessing.py`.

1. Lowercase and normalize apostrophes.
2. Expand negative contractions (`don't` → `do not`, `can't` → `can not`, `won't` → `will not`);
   other clitics (`'s`, `'m`, `'re`, ...) are dropped.
3. Tokenize with a regex that keeps only words. Punctuation and emojis are removed;
   `[NAME]` and `[RELIGION]` are kept as single tokens.
4. Remove English stopwords (scikit-learn list) **except negations** (`no`, `not`, `nor`,
   `never`, `cannot`, `nothing`, `none`, `nobody`, `neither`, `nowhere`). In the final dataset,
   27% of the comments (273 of 1,000) contain a negation: 33% of the negative comments versus
   21% of the positive ones. Removing it would flip the meaning
   (e.g. "they don't help you" → "help").

## `processed/`

Stratified 80/20 split of the 1,000 balanced comments (`src/split.py`, seed 42).

| File | Rows | Positive | Negative |
|------|-----:|---------:|---------:|
| `train.csv` | 800 | 400 | 400 |
| `test.csv` | 200 | 100 | 100 |

Columns: `comment_id`, `text` (original), `clean_text` (preprocessed tokens joined by spaces;
use `clean_text.split()` to get the tokens), `sentiment` (`positive` / `negative`) and
`label` (positive = 1, negative = 0).

Regenerate from the repository root:

```bash
python -m src.split
```

Load them in Python with `src.split.load_processed()`.
