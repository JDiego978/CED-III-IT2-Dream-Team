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
