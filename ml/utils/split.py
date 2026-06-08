from sklearn.model_selection import train_test_split
import pandas as pd

def split_data(
    df: "pd.DataFrame",
    test_size: float = 0.2,
    random_state: int = 42
) -> None:
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"]
    )

    train_df = pd.DataFrame({
        "text": X_train,
        "label": y_train
    })

    test_df = pd.DataFrame({
        "text": X_test,
        "label": y_test
    })

    train_df.to_csv("artifacts/train.csv", index=False)
    test_df.to_csv("artifacts/test.csv", index=False)

    return train_df, test_df