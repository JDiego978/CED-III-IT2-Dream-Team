# CED-III-IT2-Dream-Team

Integrative Task 2 — Computación y Estructuras Discretas III (2026-2), Universidad Icesi.

## Project overview

Binary sentiment analysis (positive vs. negative) on Reddit comments from the
[GoEmotions](https://www.kaggle.com/datasets/debarshichanda/goemotions) dataset
(Demszky et al., ACL 2020). We compare:

1. A `DummyClassifier` baseline
2. A Dense Neural Network
3. A vanilla RNN
4. An LSTM
5. A Transformer-based model (DistilBERT / BERT) as an extension

The 27 emotions are mapped to sentiment groups with the authors' official mapping. Only comments
whose emotions all belong to the positive or the negative group are kept (neutral, ambiguous and
mixed comments are discarded), duplicates are removed, and a balanced dataset of
500 positive + 500 negative comments is sampled with a fixed random seed.

## Team

| Name                    | GitHub           |
|-------------------------|------------------|
| Daniel Arbelaez F       | D-Arbelaez74     |
| Juan Diego Valverde F   | JDiego978        |
| Nicolas Arosemena       | NicolasArosemena |
| Elias Saldarriaga       | elias06sg        |

## Repository structure

```
README.md
requirements.txt
data/
├── raw/             # original GoEmotions files from Kaggle (~4 MB, included)
├── processed/       # train.csv (640), validation.csv (160), test.csv (200)
└── README.md        # dataset source, decisions and preprocessing
notebooks/           # 01_eda, 02_baseline_model, 03_dense_rnn_lstm,
                     # 04_transformer_extension, 05_model_comparison
src/                 # data: data_loader, sampling, preprocessing, split, sequences
                     # models: models, train, tune, transformer
                     # evaluation: evaluate, comparison, visualize
outputs/             # figures, metrics, saved models
docs/                # report, presentation, AI usage
prompts/             # record of generative-AI usage
logs/                # training logs and experiment notes
```

## Setup

```bash
git clone https://github.com/JDiego978/CED-III-IT2-Dream-Team.git
cd CED-III-IT2-Dream-Team
python -m venv .venv
.venv\Scripts\activate        # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Use Python 3.10–3.12 (PyTorch and TensorFlow wheels may lag behind newer Python versions).
The Transformer notebook runs on CPU, but a CUDA GPU makes fine-tuning much faster. On a machine
with an NVIDIA GPU install the CUDA build of PyTorch **before** the requirements:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

The first run downloads `distilbert-base-uncased` (~270 MB) from Hugging Face.

## How to run

1. The raw GoEmotions files are already in `data/raw/` and the processed splits in
   `data/processed/`. To regenerate the processed data from the raw files:

   ```bash
   python -m src.split
   ```

2. Run the notebooks in `notebooks/` in numeric order. In VS Code, select the kernel of the
   environment where `requirements.txt` was installed.
3. Models load the data with:

   ```python
   from src.split import load_processed
   train, validation, test = load_processed()
   ```

   Tune hyperparameters on `validation`; use `test` only for the final evaluation.

4. Every model notebook saves its results in `outputs/metrics/` under the model's name (`dense`,
   `rnn`, `lstm`, `distilbert`): `<model>_metrics.csv` (metrics per split),
   `<model>_test_predictions.csv` (one row per test comment) and `<model>_complexity.json`
   (parameters and training/inference time). Notebook 05 only reads these files, so it runs in
   seconds and must be re-run whenever a model changes.

| Notebook | What it does | Run time |
|---|---|---|
| `01_eda` | Exploratory analysis of GoEmotions and of the 1,000-comment sample | ~1 min |
| `02_baseline_model` | `DummyClassifier` baseline and its variability over 1,000 seeds | ~1 min |
| `03_dense_rnn_lstm` | Hyperparameter search and final training of Dense, RNN and LSTM | a few min (CPU) |
| `04_transformer_extension` | DistilBERT: tuning grid, test with 5 seeds, attention vs occlusion | ~30 min on a GTX 1650 Ti |
| `05_model_comparison` | Metrics, McNemar tests, confusion matrices, cost and Turing Machine comparison | seconds |

Notebook 04 saves the fine-tuned model in `outputs/saved_models/distilbert/` (not versioned,
~260 MB); its interpretability section needs that folder, so run the notebook from the top.

## Results

Test set, 200 comments (100 per class), each model evaluated once:

| Model | Accuracy | F1 | Kappa |
|---|---:|---:|---:|
| Baseline (`most_frequent`) | 0.500 | 0.000 | 0.00 |
| Dense | 0.750 | 0.742 | 0.50 |
| RNN | 0.640 | 0.681 | 0.28 |
| LSTM | 0.745 | 0.738 | 0.49 |
| DistilBERT | **0.890** | **0.890** | **0.78** |

DistilBERT is significantly better than every other model (McNemar test with Holm correction);
Dense and LSTM are tied. See `docs/report.md` for the full analysis.
