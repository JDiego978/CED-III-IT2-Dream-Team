# Sentiment Analysis on Reddit Comments: Dense, RNN, LSTM and Transformer Models

Dream Team — Computación y Estructuras Discretas III, Universidad Icesi, 2026-2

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

## 3. Neural models

All three models share the same input and output, so the only thing that changes between them is the
middle layer. Each comment becomes a sequence of 20 token ids, built from a vocabulary learned on the
training set only (tokens seen at least twice; `<PAD>` = 0 and `<OOV>` = 1). An `Embedding` layer turns
every id into a dense vector and uses `mask_zero=True`, so the padding positions are ignored by the
layers that come after it. The output is a single sigmoid unit that gives the probability of the
positive class, and a comment is labeled positive when that probability is at least 0.5.

All models are trained the same way: binary cross-entropy, the Adam optimizer, batches of 32, at most
30 epochs and seed 42. Training stops early when the validation loss has not improved for 4 epochs,
and the weights of the best epoch are restored.

### 3.1 Dense neural network

The Dense model averages the embeddings of the real tokens (`GlobalAveragePooling1D`) and passes that
average through a `Dense` layer with ReLU, then dropout and the output unit. Because it averages, it
ignores word order: "not good" and "good not" look the same to it. It works like a weighted bag of
words, which makes it the simplest point of comparison for the sequential models.

### 3.2 Vanilla RNN

The RNN (`SimpleRNN`) reads the comment one token at a time and updates a hidden state after each one,
so the order of the words now matters. The final state summarizes the whole comment and goes to dropout
and the output unit. Its weakness is memory: during training the gradient shrinks as it travels back
through the steps (the vanishing gradient problem), so the first tokens of a comment have less influence
than the last ones.

### 3.3 LSTM

The LSTM [2] keeps the same structure as the RNN but replaces its cell with one that has a separate
cell state and three gates (input, forget and output). The gates learn what to store, what to forget
and what to show at each step, which lets information travel further along the sequence without
fading. The model is `Embedding → LSTM → Dropout → Dense(1, sigmoid)`.

**Why early stopping.** Before tuning, we trained the LSTM for 30 full epochs and compared it with the
same model using early stopping. Without it, the model memorized the training set (train accuracy 0.98)
while the validation loss tripled, from 0.65 at epoch 4 to 1.56 at epoch 30. Validation accuracy barely
moved (about 0.69), which means the model was not learning anything new, only becoming overconfident
in its mistakes. Early stopping kept the epoch with the lowest validation loss and needed far fewer
epochs, so we used it for every model.

**Exploratory search.** We then ran a first search over 24 LSTM configurations (16, 32 or 64 units;
batch size 16 or 32; dropout 0.3 or 0.5; minimum token frequency 1 or 2), choosing by validation loss.
The clearest result concerns the vocabulary: the eight best configurations all used a minimum frequency
of 2. Keeping tokens that appear only once adds hundreds of ids the model sees a single time, and with
64 units the model collapsed to predicting almost everything as negative (recall 0.10). This is why the
final vocabulary drops tokens seen only once.

**Final tuning.** For the final comparison, the three models were tuned with the same grid so that none
of them gets an advantage: embedding size {16, 32}, hidden units {16, 32}, dropout {0.2, 0.4} and
learning rate {0.001, 0.0005}, 16 combinations per model, chosen by validation F1. The test set was not
used at any point of this process. Table 2 shows the selected configurations.

| Model | Embedding | Units | Dropout | Learning rate | Epochs | Parameters |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 32 | 32 | 0.2 | 0.001 | 13 | 18,337 |
| RNN | 16 | 32 | 0.2 | 0.0005 | 14 | 10,225 |
| LSTM | 32 | 32 | 0.4 | 0.0005 | 11 | 25,601 |

*Table 2. Best configuration of each model on validation, epochs run before early stopping, and number of trainable parameters.*

The LSTM chose the highest dropout and the lower learning rate. Both slow down memorization, which
fits what the early stopping experiment showed: with only 640 training comments, the main risk is
overfitting.

## 4. Results

Each model was evaluated once on the test set with its final configuration (Table 3).

| Model | Accuracy | Precision | Recall | F1 | Kappa |
|---|---:|---:|---:|---:|---:|
| Baseline (`most_frequent`) | 0.500 | 0.000 | 0.000 | 0.000 | 0.00 |
| Dense | **0.750** | **0.766** | 0.720 | **0.742** | **0.50** |
| RNN | 0.640 | 0.611 | **0.770** | 0.681 | 0.28 |
| LSTM | 0.745 | 0.758 | 0.720 | 0.738 | 0.49 |

*Table 3. Test results (200 comments, 100 per class). Positive class = 1.*

| Model | Train acc. | Validation acc. | Test acc. | Training time (s) | Inference (ms/comment) |
|---|---:|---:|---:|---:|---:|
| Dense | 0.952 | 0.725 | 0.750 | 2.1 | 0.12 |
| RNN | 0.936 | 0.675 | 0.640 | 8.4 | 0.57 |
| LSTM | 0.891 | 0.744 | 0.745 | 10.2 | 0.80 |

*Table 4. Accuracy on each part and training cost (CPU).*

**All three models clearly beat the baseline.** Each one is above the 0.58 accuracy and 0.15 kappa that
separate a real model from guessing on this test set (Section 2).

**The LSTM and the Dense model are tied.** They differ by 0.005 accuracy, which is a single comment out
of 200, far inside the ±6.9 point margin of the test set. The LSTM had the best validation score (0.744)
and is the most consistent across validation and test, but it does not beat the much simpler Dense model.
The reason is the data: after preprocessing, comments have 6.4 tokens on average and 17 at most, so there
are no long-range dependencies for the LSTM's memory to exploit. On such short texts, knowing which words
appear is almost as useful as knowing their order.

**The vanilla RNN is the weakest and least stable model.** It dropped from 0.675 on validation to 0.640
on test, and its high recall with low precision shows that it labels too many comments as positive. Its
kappa of 0.28 is about half that of the other two.

**The LSTM overfits the least.** Its gap between train and test accuracy is 0.15, against 0.20 for the
Dense model and 0.30 for the RNN, thanks to its higher dropout and lower learning rate. The price is
cost: it has the most parameters and takes about five times longer to train than the Dense model.

**Limitation.** These results come from a single seed on a small dataset. In our own runs, changing only
the initial weights moved the LSTM's validation accuracy by about 0.04, which is larger than the
difference between the LSTM and the Dense model. The ranking between those two should therefore be read
as a tie, not as a win for either one.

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
