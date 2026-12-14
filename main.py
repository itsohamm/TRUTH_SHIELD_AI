import json
import os
import re
from datetime import datetime

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ---------- Paths (kahin se bhi run karo, sahi chalenge) ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "news_detection", "dataset.csv")
HISTORY_PATH = os.path.join(BASE_DIR, "analysis_history.json")

print("RUNNING FILE:", os.path.abspath(__file__))

# ---------- preprocess.py ka cleaning function use karo ----------
def _fallback_clean(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


clean_text = _fallback_clean
try:
    import preprocess
    for _name in ("clean_text", "clean_news", "preprocess_text", "preprocess"):
        if callable(getattr(preprocess, _name, None)):
            clean_text = getattr(preprocess, _name)
            break
except ImportError:
    pass

# ---------- Rule-based keywords (apni list yahan edit karo) ----------
SUSPICIOUS_KEYWORDS = [
    "share immediately", "shocking", "secret", "miracle", "guaranteed",
    "100% true", "share before deleted", "free money", "urgent", "hoax",
    "cure", "they don't want you to know",
]

# Agar dataset me labels 0/1 hain to yahan meaning check kar lena
NUMERIC_LABEL_MAP = {1: "REAL", 0: "FAKE"}


def detect_keywords(cleaned):
    return [k for k in SUSPICIOUS_KEYWORDS if k in cleaned]


# ---------- ML part ----------
def normalize_label(value):
    if isinstance(value, str):
        v = value.strip().upper()
        if v in ("0", "1"):
            return NUMERIC_LABEL_MAP[int(v)]
        return v
    return NUMERIC_LABEL_MAP.get(int(value), str(value))


def train_model():
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset nahi mila: {DATASET_PATH}")

    df = pd.read_csv(DATASET_PATH)
    lower = {c.lower().strip(): c for c in df.columns}

    text_col = next((lower[c] for c in
                     ["text", "news", "content", "headline", "statement", "title"]
                     if c in lower), df.columns[0])
    label_col = next((lower[c] for c in
                      ["label", "target", "class", "category"]
                      if c in lower), df.columns[-1])

    df = df[[text_col, label_col]].dropna()
    X = df[text_col].apply(clean_text)
    y = df[label_col].apply(normalize_label)

    if y.nunique() < 2:
        raise ValueError("Dataset me FAKE aur REAL dono classes chahiye.")

    vectorizer = TfidfVectorizer()
    model = LogisticRegression(max_iter=1000)
    model.fit(vectorizer.fit_transform(X), y)
    return vectorizer, model


def ml_predict(vectorizer, model, cleaned):
    vec = vectorizer.transform([cleaned])
    label = model.predict(vec)[0]
    confidence = model.predict_proba(vec).max() * 100
    return f"{label} (confidence: {confidence:.1f}%)"


# ---------- History ----------
def save_history(report):
    history = []
    if os.path.exists(HISTORY_PATH):
        try:
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            history = data if isinstance(data, list) else [data]
        except (json.JSONDecodeError, OSError):
            history = []
    history.append(report)
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4, ensure_ascii=False)


# ---------- Main analysis ----------
def analyze_news(news):
    print("\n===== TRUTH SHIELD AI =====")
    cleaned_news = clean_text(news)
    print("Cleaned News:", cleaned_news)

    detected = detect_keywords(cleaned_news)

    vectorizer, model = train_model()
    prediction = ml_predict(vectorizer, model, cleaned_news)

    print("\n===== ANALYSIS REPORT =====")
    if detected:
        print("Potential Suspicious Indicators Found!")
    else:
        print("No suspicious keywords detected.")

    print("Indicators:", detected)
    print("ML Prediction:", prediction)
    print("(Experimental: model sirf 8 toy examples par trained hai)")
    print("Verification still required.")

    report = {
        "original_news": news,
        "cleaned_news": cleaned_news,
        "detected_keywords": detected,
        "ml_prediction": prediction,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_history(report)
    print("Analysis saved successfully!")


if __name__ == "__main__":
    news = input("Enter News Article: ").strip()
    if news:
        analyze_news(news)
    else:
        print("Kuch text enter nahi kiya.")