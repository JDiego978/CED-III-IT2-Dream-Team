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
notebooks/           # 01_eda, 02_baseline_model, 03_dense_rnn_lstm, 04_transformer_extension
src/                 # data_loader, sampling, preprocessing, split (+ models, train, evaluate)
outputs/             # figures, metrics, saved models
docs/                # report.pdf, presentation.pdf, references.bib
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

## Status

Work in progress. Data preparation, EDA and baseline come first; neural models and the
Transformer extension follow.
