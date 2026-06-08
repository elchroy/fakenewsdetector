# models/dl_registry.py

# This file is for registering deep learning models like LSTMs, CNNs, etc.

from dl.models.cnn import TextCNN
from dl.models.bilstm import BiLSTM
from dl.models.transformer import TransformerClassifier

DL_MODELS = {
    "CNN": TextCNN,
    # "BiLSTM": BiLSTM,
    # "DistilBERT": TransformerClassifier
}