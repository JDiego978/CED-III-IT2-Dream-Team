# Experiment Notes

## LSTM: training with and without early stopping

**Question:** Does the LSTM overfit, and should training stop early?

**Setup:**
- Model: Embedding(32), LSTM(32), Dropout(0.3), Dense(1, sigmoid)
- Training: Adam, binary cross-entropy, batch size 32, up to 30 epochs
- Data: 640 train and 160 validation comments, `min_freq=2`, seed 42
- Early stopping: monitors `val_loss`, patience 5, restores the best weights
- The test set was not used

**Results:**

| Run | Epochs run | Epoch kept | Train loss | Train acc. | Val loss | Val acc. |
|---|---:|---:|---:|---:|---:|---:|
| Without early stopping | 30 | 30 | 0.038 | 0.984 | 1.559 | 0.694 |
| With early stopping | 9 | 4 | 0.546 | 0.833 | 0.651 | 0.681 |

**Findings:**
- The model overfits after epoch 4: train loss keeps falling while validation loss rises from 0.651 to 1.559.
- Validation accuracy stays close to 0.69, so the higher loss mainly reflects overconfident predictions.
- Early stopping does not improve accuracy. The 0.013 difference is only 2 of 160 comments.

**Decision:** Use early stopping because it keeps the model with the lowest validation loss and needs 9 epochs instead of 30.

**Limitation:** These results come from a single run with one seed.
