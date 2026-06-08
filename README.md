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

Feature extraction settings used for the ML experiments:

- `TfidfVectorizer(max_features=100000, stop_words="english", ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)`
- Train/test split: `80/20`, stratified, `random_state=42`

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

Final serial-training results are summarized below.

| Model | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| PassiveAggressive | 0.9908 | 0.9928 | 0.9889 | 0.9908 |
| LinearSVM | 0.9899 | 0.9925 | 0.9873 | 0.9899 |
| SGD | 0.9897 | 0.9928 | 0.9867 | 0.9897 |
| MLP | 0.9875 | 0.9871 | 0.9880 | 0.9876 |
| LogisticRegression | 0.9863 | 0.9888 | 0.9838 | 0.9863 |
| NaiveBayes | 0.9506 | 0.9585 | 0.9421 | 0.9502 |

Best model by F1 score:

- **PassiveAggressive** with **F1 = 0.9908**

Hyperparameters used in the final run:

- `PassiveAggressiveClassifier(C=1.0, max_iter=5000)`
- `LinearSVC(C=best_C_from_grid_search, max_iter=5000)`
- `SGDClassifier(loss="hinge", alpha=1e-5, max_iter=5000, n_jobs=1)`
- `MLPClassifier(hidden_layer_sizes=(256, 128), activation="relu", alpha=1e-4, learning_rate="adaptive", max_iter=50, early_stopping=True, validation_fraction=0.1)`
- `LogisticRegression(C=5.0, solver="saga", max_iter=5000, n_jobs=1)`
- `MultinomialNB(alpha=0.1)`

Training observations:

- The top four models all score above `0.987` F1, which suggests the dataset is highly learnable with sparse lexical features.
- Passive Aggressive and Linear SVM perform best, which is consistent with linear classifiers doing well on TF-IDF representations.
- Naive Bayes is still strong, but it trails the linear models by a noticeable margin.
- The small gap between precision and recall across the best models indicates balanced performance rather than a one-sided bias toward either class.

What we have learned so far:

- A cleaned, balanced news dataset can be classified very effectively using classical NLP techniques.
- TF-IDF with n-grams is already a strong baseline for fake-news detection.
- More complex architectures may still be useful, but they must beat a very strong classical baseline.
- Careful dataset attribution matters because this project builds on multiple upstream open datasets.

If you want to compare the detailed per-class behavior, check the generated reports in `artifacts/*_report.json` and the final summary in `artifacts/ml-serial-results.csv`.

## Reproducibility Notes

- Use the same Python environment and dependency versions from `requirements.txt`.
- Run steps in order: `prepare -> tune -> train`.
- Keep generated artifacts under `artifacts/` for consistent downstream evaluation.
- The final `LinearSVC` result depends on the best `C` found by `ml.tune` and saved to `artifacts/linear_svm_best_params.pkl`.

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
