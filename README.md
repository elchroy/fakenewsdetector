# News Authenticity Classification: Fake vs Real

A machine learning project for binary classification of news content into:

- `1`: Real news
- `0`: Fake news

This repository trains and evaluates text classification models on labeled news data using TF-IDF features and multiple classical ML algorithms.

## Project Scope (Current Release)

This initial release documents and supports the **ML pipeline**.

- Deep Learning (`dl/`) and Transformer Learning (`tl/`) components are in progress.
- Their full documentation and final benchmark comparisons will be added in a later release.

## Repository Structure

```text
.
├── data/
│   └── news.csv
├── artifacts/
│   ├── train.csv
│   ├── test.csv
│   ├── tfidf.pkl
│   ├── X_train_tfidf.pkl
│   ├── X_test_tfidf.pkl
│   ├── linear_svm_best_params.pkl
│   ├── *_report.json
│   └── ml-*.csv
├── ml/
│   ├── prepare.py
│   ├── tune.py
│   ├── train_parallel.py
│   ├── train-serial.py
│   ├── models/
│   │   └── ml_registry.py
│   └── utils/
│       ├── split.py
│       ├── vectorize.py
│       ├── evaluate.py
│       └── train.py
├── dl/
├── tl/
├── run.py
└── requirements.txt
```

## Dataset

Expected source file:

- `data/news.csv`

Primary dataset used in this project:

- **Real and Fake News Dataset** (Kaggle)
- Curator: **Mucahid Demircan** (Kaggle)
- License: **CC0: Public Domain**
- Composition (after curation/deduplication):
- Total samples: **45,757**
- Real news (`label=1`): **22,900** (~50.05%)
- Fake news (`label=0`): **22,857** (~49.95%)

Expected columns:

- `text`: raw news content
- `label`: binary class (`1` real, `0` fake)

## Environment Setup

### 1) Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

## ML Pipeline (Current)

Run these steps from the project root.

### Step 1: Prepare data and vectorizer

```bash
python -m ml.prepare
```

What this does:

- Loads `data/news.csv`
- Splits data into train/test (stratified)
- Saves split files:
  - `artifacts/train.csv`
  - `artifacts/test.csv`
- Builds TF-IDF features and saves:
  - `artifacts/tfidf.pkl`
  - `artifacts/X_train_tfidf.pkl`
  - `artifacts/X_test_tfidf.pkl`

### Step 2: Tune Linear SVM hyperparameter

```bash
python -m ml.tune
```

What this does:

- Runs `GridSearchCV` over `C` for `LinearSVC`
- Optimizes for F1 score (5-fold CV)
- Saves best parameter dict to:
  - `artifacts/linear_svm_best_params.pkl`

### Step 3A: Train and evaluate models (parallel)

```bash
python -m ml.train_parallel
```

Output:

- Model-level metrics summary:
  - `artifacts/ml-parallel-results.csv`
- Per-model detailed reports:
  - `artifacts/<ModelName>_report.json`

### Step 3B: Train and evaluate models (serial)

```bash
python ml/train-serial.py
```

Output:

- Model-level metrics summary:
  - `artifacts/ml-serial-results.csv`
- Trained model binaries:
  - `artifacts/<ModelName>.pkl`
- Per-model detailed reports:
  - `artifacts/<ModelName>_report.json`

### Implemented ML Models

Current registry includes:

- Naive Bayes (`MultinomialNB`)
- Logistic Regression
- Linear SVM (`LinearSVC`)
- MLP Classifier
- SGD Classifier
- Passive Aggressive Classifier

## Results

This section is intentionally left blank for now.

After the final training run, add:

- Best model and key metrics (Accuracy, Precision, Recall, F1)
- Comparative table across ML models
- Notes on error patterns and confusion matrix insights

## Reproducibility Notes

- Use the same Python environment and dependency versions from `requirements.txt`.
- Run steps in order: `prepare -> tune -> train`.
- Keep generated artifacts under `artifacts/` for consistent downstream evaluation.

## Data Source and Acknowledgements

This project uses the Kaggle dataset **Real and Fake News Dataset** curated by **Mucahid Demircan**.

The curated dataset aggregates and deduplicates multiple earlier open datasets. If you use this repository or replicate the results, please acknowledge both the curator and the original source dataset authors:

- ISOT Fake News Dataset by **@emineyetm**
- BuzzFeed News Dataset by **@mdepak**
- Fake News Detection Dataset by **@jruvika**
- BS Detector Dataset by **@mrisdal**

Suggested citation practice:

- Cite the Kaggle curated dataset (Mucahid Demircan, Real and Fake News Dataset)
- Cite each of the four source datasets listed above

## Future Work

- Add complete `dl/` training and evaluation documentation.
- Add complete `tl/` (transformer) training and evaluation documentation.
- Publish consolidated benchmark results across ML, DL, and TL pipelines.
