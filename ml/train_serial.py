from ml.models.ml_registry import load_models
import pandas as pd
from ml.utils.train import train_serial
from ml.utils.vectorize import load_vectorized_data
import joblib

train_df = pd.read_csv("artifacts/train.csv")
test_df = pd.read_csv("artifacts/test.csv")

y_train = train_df["label"]
y_test = test_df["label"]

vectorizer, X_train_tfidf, X_test_tfidf = load_vectorized_data()

best_params = joblib.load("artifacts/linear_svm_best_params.pkl")

MODELS = load_models(best_params)


train_serial(
    MODELS,
    X_train_tfidf,
    X_test_tfidf,
    y_train,
    y_test
)

