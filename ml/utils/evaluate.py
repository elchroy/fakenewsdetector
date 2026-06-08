from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

def evaluate_model(
    model,
    X_train,
    X_test,
    y_train,
    y_test,
):
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    
    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
        # "preds": preds,
        # "classification_report": classification_report(y_test, preds, output_dict=True),
        # "confusion_matrix": confusion_matrix(y_test, preds)
    }

    res = {
        "classification_report": classification_report(y_test, preds, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist()
    }

    return metrics, res

def print_full_evaluation(model, X_test, y_test):
    preds = model.predict(X_test)

    print(classification_report(y_test, preds))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, preds))