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
The resulting counts match those reported by the authors (Table 1). Only positive and negative
comments are used.

| Group | positive | neutral | negative | ambiguous | mixed |
|---|---:|---:|---:|---:|---:|
| Comments | 19,020 | 16,021 | 10,217 | 4,805 | 4,200 |

*Table 1. Sentiment groups in the filtered GoEmotions corpus (54,263 comments).*

**Balanced dataset.** From the 29,237 positive/negative comments we remove duplicated texts
(29,059 left) and comments left empty by preprocessing (29,044 left; 18,857 positive and 10,187
negative). The classes are imbalanced (almost 2:1), so we draw a random sample of **500 positive
and 500 negative** comments with a fixed seed (42). A stratified 80/20 split gives 800 training
and 200 test comments, each exactly balanced. Duplicates are removed before the split, so no text
appears in both parts.

**Preprocessing.** (1) Lowercasing and apostrophe normalization. (2) Negative contractions are
expanded (`don't` → `do not`). (3) Regex tokenization that keeps words only, which removes
punctuation and emojis; `[NAME]` and `[RELIGION]` are kept as single tokens. (4) Removal of English
stopwords (scikit-learn list) **except negations** (`no`, `not`, `never`, `nor`, `cannot`, ...).
We keep them because they carry sentiment: 27.3% of the comments contain a negation, in 33.4% of
the negative comments versus 21.2% of the positive ones, and "they don't help you" would become
"help". For sequence models, "not" must stay in the sequence for "not good" to be distinguishable
from "good".

**Exploratory analysis.** Comments are short: 12.5 words on average (about 6 tokens after
preprocessing), with a 95th percentile of 12 tokens and a maximum of 17, so a sequence length of
about 20 covers every comment. Length barely differs between classes (Fig. 1). Positive comments
are dominated by words such as *love*, *thanks*, *good* and *great*, negative ones by *sorry*,
*bad* and *sad*; *not* is the most frequent token in both classes.

![Comment length distribution](../outputs/figures/03_length_distribution.png)

*Figure 1. Length of the comments before (words) and after (tokens) preprocessing.*

**Baseline.** A `DummyClassifier` scores 0.50 accuracy (`most_frequent` and `stratified`) and 0.48
(`uniform`) on the test set, with Cohen's kappa of about 0. This is the floor that the neural models
must clearly exceed. With only 200 test comments, differences of one to three points between models
are not conclusive.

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
