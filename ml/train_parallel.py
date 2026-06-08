from ml.models.ml_registry import load_models
import pandas as pd
from ml.utils.train import train_parallel_worker, train_serial
from ml.utils.vectorize import load_vectorized_data
import joblib
from concurrent.futures import ProcessPoolExecutor


def main():
    train_df = pd.read_csv("artifacts/train.csv")
    test_df = pd.read_csv("artifacts/test.csv")

    y_train = train_df["label"]
    y_test = test_df["label"]

    _vectorizer, X_train_tfidf, X_test_tfidf = load_vectorized_data()

    best_params = joblib.load("artifacts/linear_svm_best_params.pkl")

    MODELS = load_models(best_params)

    tasks = [
        (
            name,
            model,
            X_train_tfidf,
            X_test_tfidf,
            y_train,
            y_test
        )
        for name, model in MODELS.items()
    ]

    with ProcessPoolExecutor(max_workers=4) as executor:
        results = list(
            executor.map(
                train_parallel_worker,
                tasks
            )
        )

        results_df = pd.DataFrame(results)

        results_df = results_df.sort_values(
            "f1",
            ascending=False
        )

        print(results_df)

        results_df.to_csv(
            "artifacts/ml-parallel-results.csv",
            index=False
        )

if __name__ == "__main__":
    main()
