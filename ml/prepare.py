import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from .utils.split import split_data
from .utils.vectorize import vectorize_data

df = pd.read_csv("data/news.csv")

train_df, test_df = split_data(df)

vectorizer = TfidfVectorizer(
    max_features=100000,
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

vectorize_data(
    vectorizer,
    train_df["text"],
    test_df["text"]
)

print("Preparation complete.")