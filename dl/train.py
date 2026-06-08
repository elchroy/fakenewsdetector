import pandas as pd
import torch

from tl.text_processing import build_tokenizer, encode_texts
from ml.utils.dataset import TextDataset
from torch.utils.data import DataLoader

from dl.utils.train_dl import train_model
from dl.utils.evaluate_dl import evaluate_dl

from dl.models.cnn import TextCNN
from dl.models.bilstm import BiLSTM

# Load data
df = pd.read_csv("data/news.csv")

# Tokenize
tokenizer = build_tokenizer(df["text"])

X = encode_texts(tokenizer, df["text"])
y = torch.tensor(df["label"].values, dtype=torch.long)

# split manually (simple version)
split = int(0.8 * len(X))

X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# loaders
train_ds = TextDataset(X_train, y_train)
test_ds = TextDataset(X_test, y_test)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=32)

# models registry
models = {
    "CNN": TextCNN(vocab_size=50000),
    "BiLSTM": BiLSTM(vocab_size=50000)
}

results = []

# device = "cuda" if torch.cuda.is_available() else "cpu"
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}")

for name, model in models.items():
    print(f"\nTraining {name}")

    trained_model = train_model(
        model,
        train_loader,
        test_loader,
        epochs=3,
        device=device
    )

    metrics = evaluate_dl(
        trained_model,
        test_loader,
        device=device
    )
    metrics["model"] = name

    results.append(metrics)

print(results)
