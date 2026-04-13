import os
import joblib
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# 1. Препроцессинг текста
def preprocess_text(text: str) -> str:
    """
    Удаляет переносы строк.
    """
    text = text.replace("\n", " ")
  # text = " ".join(text.split())
    return text


# 2. Загрузка моделей
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# TF-IDF + Logistic Regression
tfidf_path = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
logreg_path = os.path.join(MODELS_DIR, "logreg_model.pkl")
svm_path = os.path.join(MODELS_DIR, "svm_model.pkl")

tfidf = joblib.load(tfidf_path)
logreg = joblib.load(logreg_path)
svm = joblib.load(svm_path)

# RuBERT
rubert_dir = os.path.join(MODELS_DIR, "rubert_model")

rubert_tokenizer = AutoTokenizer.from_pretrained(rubert_dir)
rubert_model = AutoModelForSequenceClassification.from_pretrained(rubert_dir)
rubert_model.eval()

# Маппинг классов
LABELS = {0: "human", 1: "ai"}

# 3. Функции инференса

def predict_tfidf_logreg(text: str):
    """
    Предсказание tf-idf + Logistic Regression.
    Возвращает (label, probability).
    """
    x = tfidf.transform([text])
    proba = logreg.predict_proba(x)[0]
    cls = int(np.argmax(proba))
    return LABELS[cls], float(proba[cls])


def predict_tfidf_svm(text: str):
    """
    Предсказание tf-idf + SVM (должен быть откалиброван).
    """
    x = tfidf.transform([text])
    proba = svm.predict_proba(x)[0]
    cls = int(np.argmax(proba))
    return LABELS[cls], float(proba[cls])


@torch.no_grad()
def predict_rubert(text: str):
    """
    Предсказание RuBERT (HuggingFace).
    """
    inputs = rubert_tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    outputs = rubert_model(**inputs)
    logits = outputs.logits[0]
    proba = torch.softmax(logits, dim=-1).cpu().numpy()
    cls = int(np.argmax(proba))

    return LABELS[cls], float(proba[cls])

# 4. Единая функция инференса
def predict_all(raw_text: str):
    """
    Выполняет предсказание всеми тремя моделями.
    Возвращает словарь с результатами.
    """
    text = preprocess_text(raw_text)

    try:
        m1_label, m1_p = predict_tfidf_logreg(text)
        m2_label, m2_p = predict_tfidf_svm(text)
        m3_label, m3_p = predict_rubert(text)

    except Exception as e:
        raise RuntimeError(f"Ошибка инференса: {e}")

    return {
        "input_text": text,
        "models": [
            {"name": "Модель 1", "type": "tfidf+logreg", "label": m1_label, "prob": m1_p},
            {"name": "Модель 2", "type": "tfidf+svm", "label": m2_label, "prob": m2_p},
            {"name": "Модель 3", "type": "rubert", "label": m3_label, "prob": m3_p},
        ]
    }