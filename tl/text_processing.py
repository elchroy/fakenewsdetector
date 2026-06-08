# # utils/text_processing.py

# from tensorflow.keras.preprocessing.text import Tokenizer
# from tensorflow.keras.preprocessing.sequence import pad_sequences
# import joblib

# def build_tokenizer(texts, max_words=50000):
#     tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
#     tokenizer.fit_on_texts(texts)

#     joblib.dump(tokenizer, "artifacts/tokenizer.pkl")
#     return tokenizer


# def encode_texts(tokenizer, texts, max_len=300):
#     seq = tokenizer.texts_to_sequences(texts)
#     return pad_sequences(seq, maxlen=max_len, padding="post")

from transformers import AutoTokenizer
import joblib

def build_tokenizer(texts, model_name="distilbert-base-uncased"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    joblib.dump(tokenizer, "artifacts/tokenizer.pkl")
    return tokenizer


def encode_texts(tokenizer, texts, max_len=256):
    encodings = tokenizer(
        list(texts),
        truncation=True,
        padding=True,
        max_length=max_len,
        return_tensors="pt"
    )

    return encodings["input_ids"]