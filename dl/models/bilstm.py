# models/deep/bilstm.py

import torch
import torch.nn as nn

class BiLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden=128):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim)

        self.lstm = nn.LSTM(
            embed_dim,
            hidden,
            batch_first=True,
            bidirectional=True
        )

        self.fc = nn.Linear(hidden * 2, 2)

    def forward(self, x):
        x = self.embedding(x)
        _, (h, _) = self.lstm(x)

        h = torch.cat((h[-2], h[-1]), dim=1)
        return self.fc(h)