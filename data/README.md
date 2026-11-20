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

Data quality was verified in the EDA: no missing texts, no comments without labels, no invalid
emotion ids and no repeated comment ids.

## Building the binary dataset

Implemented in `src/sampling.py` (`build_candidate_pool` and `balanced_sample`). Every decision is
justified with data in `notebooks/01_eda.ipynb`.

1. Map every emotion id to its group with the official mapping (`neutral` is not in the mapping).
2. A comment gets a single sentiment only if **all** its emotions belong to the same group;
   otherwise it is `mixed`. Counts over the 54,263 comments, matching the assignment:

   | positive | negative | ambiguous | neutral | mixed |
   |---------:|---------:|----------:|--------:|------:|
   | 19,020 | 10,217 | 4,805 | 16,021 | 4,200 |

3. Drop **every copy of a text whose copies received different groups** (46 texts, 136 rows; texts
   compared lowercased), because the annotators disagreed, e.g. "Amen to that!" (neutral / positive).
4. Keep only `positive` and `negative`: 29,185 comments. Ambiguous emotions have no fixed polarity
   and 23% of the mixed comments combine positive and negative emotions.
5. Preprocess the text (below) and drop the 11 comments left with no tokens.
6. Remove **duplicates of the model input**: one comment per `clean_text`, since "Thank you!" and
   "thank you !" are the same example for a model (1,024 extra copies, 146 of them spread over
   several official files). If a `clean_text` is labeled both positive and negative, all its copies
   are dropped (13 inputs, 58 comments). Result: **28,137 candidates** (18,124 positive,
   10,013 negative).
7. Sample **500 positive + 500 negative** comments with a fixed seed (`SEED = 42`), **stratified by
   emotion combination** inside each class (combinations with fewer than 10 comments are grouped).
   Over 200 seeds, simple random sampling drifts from the population's emotion profile with a mean
   total variation distance of 0.047 (up to 0.069); stratified sampling stays at 0.011 (never above
   0.016) whatever the seed.

The official train/dev/test files are pooled before sampling: they are statistically equivalent
(chi-square p = 0.60 on the sentiment groups, KS p ≥ 0.56 on length), so re-splitting loses nothing.

## Preprocessing

Implemented in `src/preprocessing.py`.

1. Replace emojis by `[EMOJI]` and text emoticons by `[SMILE]` (`:)`, `:D`, `<3`, `:))`, ...) or
   `[FROWN]` (`:(`, `:/`, ...). All three are associated with the class (`[SMILE]` in 3.1% of
   positive vs 0.4% of negative comments, `[FROWN]` in 1.6% of negative vs 0.3% of positive,
   `[EMOJI]` 2.9% vs 1.5%). Emojis are grouped because there are 190 distinct ones and most are too
   rare to be learned.
2. Lowercase and normalize apostrophes.
3. Expand negative contractions (`don't` → `do not`, `can't`, `won't`, `ain't`, `shan't`); drop the
   other clitics (`'s`, `'re`, `'ve`, `'ll`, `'d`, `'m`). Words between single quotes are kept.
4. Tokenize with a regex that keeps letters only (accented letters included), which removes
   punctuation and digits. `[NAME]`, `[RELIGION]`, `[EMOJI]`, `[SMILE]` and `[FROWN]` are kept as
   single tokens; in `clean_text` they appear in lowercase (`[name]`, `[emoji]`, `[smile]`, ...).
5. Remove English stopwords (scikit-learn list) **except negations** (`no`, `not`, `nor`,
   `never`, `cannot`, `nothing`, `none`, `nobody`, `neither`, `nowhere`). 36.0% of the negative
   comments contain a negation versus 18.1% of the positive ones (chi-square p ≈ 6·10⁻²⁵⁵), and
   removing it would flip the meaning (e.g. "I don't think you understand" → "think understand").

Known limitation: the stopword list also removes intensifiers such as *more*, so "Couldn't agree
more" becomes `not agree`.

## `processed/`

Implemented in `src/split.py` (seed 42). Each class is split separately, stratified by emotion
combination, so every part is exactly 50/50 and keeps the same emotion profile.

| File | Rows | Positive | Negative | Use |
|------|-----:|---------:|---------:|-----|
| `train.csv` | 640 | 320 | 320 | Fit the models |
| `validation.csv` | 160 | 80 | 80 | Tune hyperparameters (epochs, batch size, hidden units) |
| `test.csv` | 200 | 100 | 100 | Final evaluation only, once |

No text and no `clean_text` is shared between parts. With 200 test comments the 95% margin of the
accuracy is about ±6.9 points, so smaller differences between models are within the noise.

Columns: `comment_id`, `text` (original), `clean_text` (preprocessed tokens joined by spaces;
use `clean_text.split()` to get the tokens), `sentiment` (`positive` / `negative`) and
`label` (positive = 1, negative = 0).

Facts the neural models depend on (see the EDA): the longest comment has 17 tokens (a maximum sequence
length of 20 covers all of them), the training vocabulary has 1,925 tokens of which 72% appear only
once, and about 36% of the validation/test tokens never appear in training.

Regenerate from the repository root:

```bash
python -m src.split
```

Load them in Python with `train, validation, test = src.split.load_processed()`.
