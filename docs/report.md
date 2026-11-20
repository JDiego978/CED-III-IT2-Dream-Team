# Sentiment Analysis on Reddit Comments: Dense, RNN, LSTM and Transformer Models

Dream Team — Computación y Estructuras Discretas III, Universidad Icesi, 2026-2

> Draft. Sections 1 and 2 are complete. Sections 3 to 6 are written by the rest of the team.

## 1. Introduction and objectives

Reddit comments are short, informal and emotionally charged: they contain slang, irony and
offensive language, and a single comment can express several emotions. This makes them a hard test
for sentiment classifiers. This project builds a **binary sentiment classifier (positive vs.
negative)** with supervised learning on the GoEmotions corpus [1] and compares four neural
architectures against a trivial baseline:

1. a Dense neural network, which sees the comment as an unordered bag of features;
2. a vanilla Recurrent Neural Network (RNN), which reads tokens one at a time and carries a hidden state;
3. an LSTM [2], whose gated cell state mitigates the vanishing gradient of the vanilla RNN;
4. a Transformer encoder (DistilBERT [4], a distilled version of BERT [3]), which replaces
   recurrence with attention over the whole sequence.

The comparison connects each architecture with the notions of **memory, computation and
generalization** introduced through Turing Machines [5]: a Turing Machine reads a tape
sequentially and rewrites its state, which resembles how an RNN or LSTM processes a comment, while
attention gives direct access to every position without sequential reads.

**Objectives.** (i) Build a reproducible, balanced binary dataset from GoEmotions. (ii) Establish
a baseline with a `DummyClassifier`. (iii) Train and tune the Dense, RNN and LSTM models and
evaluate them with accuracy, precision, recall, F1-score and Cohen's kappa. (iv) Compare them with
a small Transformer in terms of performance, training complexity and interpretability.

## 2. Data and preprocessing

**Dataset.** We use the filtered version of GoEmotions [1] (at least two raters agreed on the
label): 54,263 comments with at most 30 tokens, labeled with 27 emotions or neutral. Person names
and religion terms are masked as `[NAME]` and `[RELIGION]`.

**Sentiment identification.** Each emotion id is mapped to a group with the authors' official
mapping (12 positive, 11 negative, 4 ambiguous emotions; neutral is outside the mapping). A comment
receives a sentiment only if **all** its emotions belong to the same group; otherwise it is `mixed`.
The resulting counts match those given in the assignment (Table 1). Only positive and negative
comments are used: neutral comments carry no polarity, ambiguous emotions co-occur with both
polarities (51% with positive, 28% with negative emotions), and 23% of the mixed comments combine
positive and negative emotions, a contradictory label for a binary task.

| Group | positive | neutral | negative | ambiguous | mixed |
|---|---:|---:|---:|---:|---:|
| Comments | 19,020 | 16,021 | 10,217 | 4,805 | 4,200 |

*Table 1. Sentiment groups in the filtered GoEmotions corpus (54,263 comments).*

**Data quality and cleaning.** The raw data has no missing texts, invalid labels or repeated ids.
Two issues are fixed: 46 texts whose copies received different groups (unreliable labels, e.g. "Amen
to that!" as neutral and positive) are dropped entirely, and duplicates are removed at the level of the
preprocessed text that the models actually see: "Thank you!" and "thank you !" are the same example
(1,024 extra copies, 146 of them spread over several official files, which would leak between train
and test). Inputs labeled both positive and negative are dropped (e.g. "Couldn't agree more" was
labeled negative 5 times out of 6). The official train/dev/test files are statistically equivalent
(chi-square p = 0.60 on the groups, KS p ≥ 0.56 on length), so we pool them and build our own split.

**Preprocessing.** (1) Emojis are replaced by `[EMOJI]` and text emoticons by `[SMILE]` or `[FROWN]`.
(2) Lowercasing. (3) Negative contractions are expanded (`don't` → `do not`). (4) Regex tokenization
that keeps letters only, which removes punctuation; the masks are kept as single tokens. (5) Removal of
English stopwords (scikit-learn list) **except negations** (`no`, `not`, `never`, ...). Stopword removal
halves the sequence length (12.8 → 6.2 tokens). Negations are kept because 36.0% of the negative comments
contain one versus 18.1% of the positive ones (chi-square p ≈ 6·10⁻²⁵⁵). Emoticons and emojis are also
associated with the class (`[SMILE]` in 3.1% of positive vs 0.4% of negative comments, p ≈ 3·10⁻⁵²);
emojis are grouped into one token because 190 distinct emojis are too rare to be learned one by one.
The 11 comments left empty are dropped, leaving 28,137 candidates (18,124 positive, 10,013 negative).

**Balanced sample.** On the natural 1.81:1 distribution, always predicting "positive" already gives
64.4% accuracy, so we balance the classes and sample **500 positive and 500 negative** comments with a
fixed seed (42). Over 200 seeds, simple random sampling drifts from the population's emotion profile
(mean total variation distance 0.047, up to 0.069), so the sample is **stratified by emotion
combination** inside each class, which keeps the distance at 0.011 (never above 0.016) for any seed.

**Split.** Each class is split separately and stratified by emotion into **640 training, 160
validation and 200 test** comments (exactly 50/50 in each part, no shared input). Validation is used
to tune hyperparameters; the test set only for the final comparison. With 200 test comments the
95% margin of the accuracy is ±6.9 points; a larger test set (300) would gain only 1.2 points while
removing 100 comments from training.

**Exploratory analysis.** Comments have 13.1 words on average and 6.4 tokens after preprocessing;
the longest has 17 tokens, so a maximum sequence length of 20 covers all of them (Fig. 1). Length does
not differ significantly between classes (KS p = 0.33). The training vocabulary is sparse: 72% of its
1,925 tokens appear only once and about 36% of the test tokens never appear in training, which makes
models with embeddings learned from scratch prone to overfitting. The most discriminative tokens
(log-odds ratio) are *love*, *thanks*, *good*, *great*, `[SMILE]` for positive and *not*, *sorry*, *sad*,
*hate*, *bad*, `[FROWN]` for negative.

![Comment length distribution](../outputs/figures/eda_12_length_distribution.png)

*Figure 1. Comment length in words and in tokens after preprocessing, and cumulative share of comments.*

**Baseline.** A `DummyClassifier` (`most_frequent`) scores 0.50 accuracy and a kappa of 0. The random
strategies average 0.50 over 1,000 seeds, but 95% of their runs fall between 0.43 and 0.575, so a
model must clearly exceed about 0.58 accuracy (and a kappa of about 0.15) before it can be told apart
from guessing on this test set.

<!-- Sections 3-6: models, evaluation, comparative analysis, conclusions (teammates) -->

## References

[1] D. Demszky, D. Movshovitz-Attias, J. Ko, A. Cowen, G. Nemade, and S. Ravi, "GoEmotions: A
Dataset of Fine-Grained Emotions," in *Proc. 58th Annual Meeting of the ACL*, 2020, pp. 4040–4054.
doi: 10.18653/v1/2020.acl-main.372.

[2] S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," *Neural Computation*, vol. 9,
no. 8, pp. 1735–1780, 1997.

[3] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of Deep Bidirectional
Transformers for Language Understanding," in *Proc. NAACL-HLT*, 2019.

[4] V. Sanh, L. Debut, J. Chaumond, and T. Wolf, "DistilBERT, a distilled version of BERT:
smaller, faster, cheaper and lighter," arXiv:1910.01108, 2019.

[5] A. M. Turing, "On Computable Numbers, with an Application to the Entscheidungsproblem,"
*Proc. London Mathematical Society*, vol. s2-42, no. 1, pp. 230–265, 1936.
