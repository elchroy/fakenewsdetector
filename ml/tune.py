# ml/tune.py

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.svm import LinearSVC
from ml.utils.vectorize import load_vectorized_data
    
train_df = pd.read_csv("artifacts/train.csv")

y_train = train_df["label"]

_, X_train_tfidf, _ = load_vectorized_data()

param_grid = {
    "C": [0.1, 0.5, 1, 2, 5]
}

grid = GridSearchCV(
    LinearSVC(),
    param_grid,
    scoring="f1",
    cv=5,
    n_jobs=-1,
    verbose=3
)

grid.fit(X_train_tfidf, y_train)

print("Best params:", grid.best_params_)
print("Best score:", grid.best_score_)

joblib.dump(
    grid.best_params_,
    "artifacts/linear_svm_best_params.pkl"
)