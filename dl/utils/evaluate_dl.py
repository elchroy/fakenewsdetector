import torch
from sklearn.metrics import accuracy_score, f1_score

def evaluate_dl(model, test_loader, device="cpu"):

    model.eval()
    preds, true = [], []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            outputs = model(X_batch)
            predicted = torch.argmax(outputs, dim=1).cpu()

            # preds.extend(predicted.numpy())
            # true.extend(y_batch.numpy())
            preds.extend(predicted.cpu().numpy())
            true.extend(y_batch.cpu().numpy())

    return {
        "accuracy": accuracy_score(true, preds),
        "f1": f1_score(true, preds)
    }