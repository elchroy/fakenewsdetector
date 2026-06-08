import joblib

from ml.utils.evaluate import evaluate_model, print_full_evaluation
import pandas as pd

def train_serial(
    models: dict,
    X_train_tfidf,
    X_test_tfidf,
    y_train,
    y_test
):
    results = []

    for name, model in models.items():
        print(f"Training {name}")

        metrics = {
            "model": name
        }
        _metrics, _res = evaluate_model(
            model,
            X_train_tfidf,
            X_test_tfidf,
            y_train,
            y_test
        )

        joblib.dump(
            model,
            f"artifacts/{name}.pkl"
        )

        metrics.update(_metrics)
        save_res(name, _res)
        # print_full_evaluation(model, X_test_tfidf, y_test)

        results.append(metrics)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values("f1", ascending=False)

    print(results_df)
    results_df.to_csv(
        "artifacts/ml-serial-results.csv",
        index=False
    )

def save_res(name, res):
    import json
    with open(f"artifacts/{name}_report.json", "w") as f:
        json.dump(res, f, indent=4)


def train_parallel_worker(args):
    name, model, X_train, X_test, y_train, y_test = args

    metrics, res = evaluate_model(
        model,
        X_train,
        X_test,
        y_train,
        y_test
    )

    save_res(name, res)

    metrics["model"] = name

    return metrics