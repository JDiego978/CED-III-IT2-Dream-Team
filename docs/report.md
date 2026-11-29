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

## 3.4. Neural models: Dense NN and Simple RNN

Both models use the shared word-level vocabulary built from the 640 training comments (`MAX_LEN = 20`, `mask_zero=True`) and are trained with Adam (`binary_crossentropy`) and `EarlyStopping` on `validation` loss (`patience=4`, `restore_best_weights=True`).

- Dense NN (`dense`): `Embedding` → `GlobalAveragePooling1D` → `Dense(relu)` → `Dropout` → `Dense(1, sigmoid)`. Early stopping triggered at epoch 13 and restored epoch 9 (`val_loss = 0.5143`).
- Simple RNN (`simple_rnn`): `Embedding` → `SimpleRNN` → `Dropout` → `Dense(1, sigmoid)`. Early stopping triggered at epoch 14 and restored epoch 10 (`val_loss = 0.6493`).

Results obtained from the test in console:

| Model | Split | Accuracy | Precision | Recall | F1 | Kappa |
|---|---|---:|---:|---:|---:|---:|
| `dense` | train | 0.952 | 0.983 | 0.919 | 0.950 | 0.903 |
| `dense` | validation | 0.725 | 0.731 | 0.712 | 0.722 | 0.450 |
| `dense` | test | **0.750** | 0.766 | 0.720 | **0.742** | **0.500** |
| `simple_rnn` | train | 0.936 | 0.921 | 0.953 | 0.937 | 0.872 |
| `simple_rnn` | validation | 0.675 | 0.659 | 0.725 | 0.690 | 0.350 |
| `simple_rnn` | test | **0.640** | 0.611 | 0.770 | **0.681** | **0.280** |


The most important things we found were that these two models outperform the DummyClassifier with a baseline accuracy of 0.58. Yet, both of the models have a significant overfitting, which is expected given the small training set of 640 comments that were used in the final test. On these short comments, that are 6.4 tokens on average, the Dense model outperforms the SimpleRNN by 11 acuracy points on test, having results of (0.750 vs 0.640) and keeps a balanced precision-recall rate of 0.766 vs 0.720. On the other hand the SimpleRNN model has a higher recall at the expense of precision (0.770 vs. 0.611).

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

## 5. Transformer extension and comparative analysis

**DistilBERT.** We fine-tune `distilbert-base-uncased` [4] (6 layers, 12 attention heads, 67M
parameters) with a two-class head on the same 640 training comments. Unlike the recurrent models it
reads the **original text** with its pretrained WordPiece tokenizer: stopwords, punctuation and word
order are context its attention was pretrained to use, and rare words are split into known sub-words,
so only 0.1% of the validation/test tokens are unknown, against 47.6% `<OOV>` with the word-level
vocabulary learned from 640 comments. All layers are trained with AdamW, weight decay 0.01, 10%
linear warm-up and mixed precision. The learning rate (2e-5, 3e-5, 5e-5), batch size (16, 32) and
number of epochs (1–4) were tuned on **validation**, repeating every configuration with 3 seeds because
with so few examples the seed alone moves the F1 by up to 0.07. The best setting, **5e-5, batch 16,
4 epochs**, reached a mean validation F1 of 0.873 ± 0.009; batch 16 won at every learning rate (twice
as many updates per epoch). Validation loss rose after epoch 2 while F1 stayed flat: the model became
over-confident without changing its decisions.

**Test results.** With that configuration fixed, the model was trained once per seed and evaluated
once on test. The official run (seed 42, fixed in advance) scores **accuracy 0.890, precision 0.890,
recall 0.890, F1 0.890 and kappa 0.780**; over 5 seeds the mean is 0.871 ± 0.012 accuracy and
0.742 ± 0.025 kappa, the range we use to compare models. Training accuracy is 0.994: with 67M
parameters the model nearly memorises the training set, yet generalises because almost all its
knowledge of English comes from pretraining, not from the 640 comments. Training takes 71 s on a
GTX 1650 Ti and inference about 3 ms per comment.

**Comparison of all models.** Table 5 puts the four models side by side on the same test set
(notebook 05). DistilBERT is 14 points of accuracy above the best model trained from scratch, and it
also has the smallest gap between train and test accuracy (0.10, against 0.15–0.30), even though it
has about 2,600 times more parameters than the LSTM.

| Model | Accuracy | F1 | Kappa | Train − test acc. | Parameters | McNemar vs DistilBERT (Holm p) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (`most_frequent`) | 0.500 | 0.000 | 0.00 | 0.00 | – | 89 vs 11, p < 10⁻¹⁴ |
| Dense | 0.750 | 0.742 | 0.50 | 0.20 | 18,337 | 35 vs 7, p < 0.001 |
| RNN | 0.640 | 0.681 | 0.28 | 0.30 | 10,225 | 56 vs 6, p < 10⁻⁹ |
| LSTM | 0.745 | 0.738 | 0.49 | 0.15 | 25,601 | 39 vs 10, p < 0.001 |
| **DistilBERT** | **0.890** | **0.890** | **0.78** | 0.10 | 66,955,010 | – |

*Table 5. Test results of every model (200 comments). The McNemar column gives the comments only
DistilBERT gets right versus the comments only the other model gets right.*

**Significance.** Accuracies on the same 200 comments are paired, so models are compared with the
exact McNemar test [12], which only counts the comments where two models disagree, with Holm
correction for the 10 pairs (notebook 05). DistilBERT is significantly better than every other model.
The RNN is significantly worse than the Dense model (p = 0.02) and the LSTM (p = 0.03), and the Dense
model and the LSTM are indistinguishable: they disagree on 31 comments, split 16 to 15 (p = 1.0).
Differences smaller than about 4–7 accuracy points between two models are within the noise of this
test set.

**Interpretability.** Attention maps are a tempting explanation, but they are not faithful here
[7, 8]. With attention rollout [6], 57% of the attention from `[CLS]` goes to `[CLS]`/`[SEP]`, 11% to
punctuation and only 32% to words, and "This is good." and "This is not good." receive almost the same
pattern despite opposite predictions (0.997 vs 0.007). Word occlusion (delete a word and measure the
change in P(positive)) does find the decisive words (*not* −0.99, *can't* −0.92) and, over the test
set, recovers the polarity cues found in the EDA (*sorry, sadly, hate* / *thank, hope, awesome*).
Because it only needs predictions, occlusion is the method that applies equally to the Dense, RNN and
LSTM models. The 22 test errors are mostly made with confidence above 0.97 and fall into sarcasm
("Improvement amirite?"), double negation ("I can't not pick [...] too damn fun") and debatable gold
labels ("He literally looks like a potato" labeled positive).

**Relation to Turing Machines.** A Turing Machine (TM) combines a finite control with an unbounded
tape read **one cell at a time** [5]. The Dense network has no memory and no notion of order: it
computes a fixed function of a bag of features. The vanilla RNN behaves like a TM that applies the
same learned transition function at every step but owns a single fixed-size cell that it overwrites
each time; with unbounded precision RNNs are Turing-complete [9], but with finite precision they act
as finite automata, and the effect of an early *not* fades as the state is rewritten (vanishing
gradient). The LSTM adds gates that learn when to write, keep or erase its cell state, which lets it
count, something a finite-precision vanilla RNN cannot do [10]. The Transformer removes the sequential
head altogether: every token reads every other token in one step (path length 1 instead of *n*),
positions are processed in parallel and the cost grows with *n*²; it is Turing-complete only under
unbounded precision and decoding steps [11], while a fixed-depth encoder like ours computes a bounded
function of a 64-token window. Neural Turing Machines [13] join both views: a recurrent controller
reading and writing an external memory through attention. Sentiment of a short comment is a finite,
decidable function, so no model needs universal computation; the decisive difference in this task is
not computational power but **prior knowledge**: DistilBERT starts from a model pretrained on about
3.3 billion words, while the other models must learn English from 640 comments.

## 6. Conclusions and future work

- Dense NN: This model had a test accuracy of 0.750 and 0.5 kappa. Is the strongest model trained because it doesn't need as much inputs as the others do to have a certain level of accuracy. With only 640 comments it is enough for the model to get to precise conclutions because the order does not affect the meaning of the message.
- Simple RNN: Had a test accuracy of 0.640 and 0.280 kappa, surpassing the baseline of 0.58. The problem of the model is that usually it is better than the Dense model with more data and longer inputs that guarantee that the order of the words is going to affect the mening of a bigger input. Because we cleaned the inputs and just received an average input of 6.4 tokens, it was too small for it to change the meaninig of the comments, besides of already having classifications of the comments by feelings. So, even though we thought the model was going to have a bigger accuracy because the order matters, in small inputs was proven that it doesn't matter.
- All four models beat the baseline. Among the models trained from scratch, the Dense network
  (0.750) and the LSTM (0.745) are tied: on comments of about 6 tokens, knowing which words appear
  is almost as useful as knowing their order, so the LSTM's memory has little to work with.
- The vanilla RNN is the weakest (0.640) and overfits the most (0.30 gap between train and test),
  in line with its single, constantly overwritten hidden state.
- A small pretrained Transformer clearly solves the task: 0.89 accuracy and 0.78 kappa on a balanced
  test set where chance is 0.50 and the baseline cannot pass about 0.58, at the price of 67M
  parameters, a GPU-friendly but heavier training and much weaker interpretability.
- With only 640 training comments, results move by several points with the random seed; reporting
  the mean over seeds and testing differences with McNemar is necessary before claiming that one
  model is better.
- Attention weights should not be read as explanations; behavioural tests such as occlusion are
  more faithful and comparable across architectures.
- The remaining errors (sarcasm, double negation, labels given without the thread's context) are
  limits of both the models and the data.

**Future work.** Use more of the 28,137 candidate comments (the 500 + 500 sample is a constraint of the
assignment), try pretrained word embeddings (GloVe) in the recurrent models to separate the effect of
the architecture from that of pretraining, compare with a Transformer trained from scratch, and
evaluate on comments with their thread context to reduce label ambiguity.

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

[6] S. Abnar and W. Zuidema, "Quantifying Attention Flow in Transformers," in *Proc. 58th Annual
Meeting of the ACL*, 2020, pp. 4190–4197.

[7] S. Jain and B. C. Wallace, "Attention is not Explanation," in *Proc. NAACL-HLT*, 2019,
pp. 3543–3556.

[8] S. Wiegreffe and Y. Pinter, "Attention is not not Explanation," in *Proc. EMNLP-IJCNLP*, 2019,
pp. 11–20.

[9] H. T. Siegelmann and E. D. Sontag, "On the Computational Power of Neural Nets," *Journal of
Computer and System Sciences*, vol. 50, no. 1, pp. 132–150, 1995.

[10] G. Weiss, Y. Goldberg, and E. Yahav, "On the Practical Computational Power of Finite Precision
RNNs for Language Recognition," in *Proc. 56th Annual Meeting of the ACL*, 2018, pp. 740–745.

[11] J. Pérez, P. Barceló, and J. Marinkovic, "Attention is Turing-Complete," *Journal of Machine
Learning Research*, vol. 22, no. 75, pp. 1–35, 2021.

[12] Q. McNemar, "Note on the Sampling Error of the Difference Between Correlated Proportions or
Percentages," *Psychometrika*, vol. 12, no. 2, pp. 153–157, 1947.

[13] A. Graves, G. Wayne, and I. Danihelka, "Neural Turing Machines," arXiv:1410.5401, 2014.
