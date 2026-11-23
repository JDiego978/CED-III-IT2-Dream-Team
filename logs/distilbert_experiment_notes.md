# DistilBERT — experiment notes

Model: `distilbert-base-uncased` (66,955,010 parameters, all fine-tuned) on a GTX 1650 Ti (4 GB),
PyTorch 2.14 + CUDA 12.6, transformers 4.57. Notebook: `notebooks/04_transformer_extension.ipynb`.
Raw per-epoch results: `logs/distilbert_training_logs.txt` and `outputs/metrics/distilbert_tuning.csv`.

## 2026-11-22 — Input checks

- Input is the original `text`, not `clean_text` (pretrained model expects natural English).
- WordPiece length: mean 19.3, max 42 tokens (train) → `MAX_LEN = 64` never truncates.
- Unknown tokens on validation/test: 47.6% with the word-level vocabulary of the recurrent models
  (`min_freq=2`) vs 0.1% `[UNK]` with WordPiece.
- Same seed twice gives identical metrics on GPU (mixed precision included).

## 2026-11-22 — Hyperparameter grid (validation only)

Grid: learning rate {2e-5, 3e-5, 5e-5} × batch {16, 32} × epochs 1–4 (one 4-epoch schedule per run,
evaluated after every epoch) × seeds {42, 7, 2024} = 18 runs, ~70 s each, ~21 min in total.

| lr | batch | best epoch | mean val F1 | std |
|---:|---:|---:|---:|---:|
| 5e-5 | 16 | 4 | **0.873** | 0.009 |
| 3e-5 | 16 | 3 | 0.851 | 0.015 |
| 5e-5 | 32 | 3 | 0.848 | 0.014 |
| 2e-5 | 16 | 4 | 0.832 | 0.010 |
| 3e-5 | 32 | 4 | 0.827 | 0.007 |
| 2e-5 | 32 | 4 | 0.804 | 0.016 |

Observations:
- Batch 16 > batch 32 at every learning rate (twice as many updates on 640 comments).
- After epoch 2 the validation loss rises (0.41 → 0.44) while F1 is flat: over-confidence, not
  worse decisions.
- Seed spread for the chosen configuration: F1 0.863–0.879.

Decision: **lr 5e-5, batch 16, 4 epochs** → `outputs/metrics/distilbert_config.json`.
Open point: the optimum is at the edge of the grid; not extended to avoid overfitting a
160-comment validation set.

## 2026-11-23 — Final evaluation on test (run once)

Configuration from `distilbert_config.json`, trained on the 640 training comments only, 5 seeds.
Official result = seed 42 (fixed in advance). Per-seed results:
`outputs/metrics/distilbert_seed_variability.csv`.

| seed | test accuracy | test F1 | test kappa |
|---:|---:|---:|---:|
| **42 (official)** | **0.890** | **0.890** | **0.780** |
| 7 | 0.860 | 0.854 | 0.720 |
| 2024 | 0.860 | 0.861 | 0.720 |
| 123 | 0.875 | 0.869 | 0.750 |
| 31415 | 0.870 | 0.865 | 0.740 |
| mean ± std | 0.871 ± 0.012 | 0.868 ± 0.014 | 0.742 ± 0.025 |

- Seed 42 happened to be the best seed on test; the mean is the fair number to compare with.
- Train accuracy 0.994 vs test 0.890: near-memorisation of train, generalisation comes from
  pretraining.
- 71 s training, 2.9 ms/comment inference (GTX 1650 Ti).
- 22 test errors (11 per class), mostly with confidence > 0.97: sarcasm ("Improvement amirite?"),
  double negation ("I can't not pick ..."), and debatable gold labels ("He literally looks like a
  potato" = positive).

## 2026-11-23 — Interpretability (official seed-42 model)

- Attention rollout from [CLS] over the test set: 57% on [CLS]/[SEP], 11% on punctuation, 32% on
  words; "This is good." and "This is not good." get almost the same pattern.
- Word occlusion (delete one word, measure ΔP(positive)): "not" −0.99, "can't" −0.92; top cues on
  test match the EDA log-odds words (sadly, sorry, hate / hope, thank, awesome).
- 43% of test predictions flip by deleting a single word; the rest rely on redundant cues.
- Conclusion: attention weights are not a faithful explanation here; occlusion is model-agnostic
  and will be reused to compare interpretability across models.
