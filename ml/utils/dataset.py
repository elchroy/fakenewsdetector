import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

class TextDataset(Dataset):
    def __init__(self, X, y):
        # self.X = torch.tensor(X, dtype=torch.long)
        # self.y = torch.tensor(y.values, dtype=torch.long)
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def build_loaders(X_train, y_train, X_test, y_test, batch_size=32):

    train_ds = TextDataset(X_train, y_train)
    test_ds = TextDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    return train_loader, test_loader