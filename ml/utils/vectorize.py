import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd

def vectorize_data(
    vectorizer: TfidfVectorizer,
    X_train: pd.Series,
    X_test: pd.Series,
):
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    joblib.dump(vectorizer, "artifacts/tfidf.pkl")
    joblib.dump(X_train_tfidf, "artifacts/X_train_tfidf.pkl")
    joblib.dump(X_test_tfidf, "artifacts/X_test_tfidf.pkl")

    return X_train_tfidf, X_test_tfidf

def load_vectorized_data():
    vectorizer = joblib.load("artifacts/tfidf.pkl")
    X_train_tfidf = joblib.load("artifacts/X_train_tfidf.pkl")
    X_test_tfidf = joblib.load("artifacts/X_test_tfidf.pkl")

    return vectorizer, X_train_tfidf, X_test_tfidf