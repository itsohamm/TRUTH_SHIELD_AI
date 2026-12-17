import json
import os
import re
from datetime import datetime

import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HISTORY_PATH = os.path.join(BASE_DIR, "analysis_history.json")
MODEL_PATH = os.path.join(BASE_DIR, "news_detection", "fake_news_model.joblib")
VECTORIZER_PATH = os.path.join(BASE_DIR, "news_detection", "vectorizer.joblib")

print("RUNNING FILE:", os.path.abspath(__file__))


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

SUSPICIOUS_KEYWORDS = [
    "share immediately", "shocking", "secret", "miracle", "guaranteed",
    "100% true", "share before deleted", "free money", "urgent", "hoax",
    "cure", "they don't want you to know",
]

NUMERIC_LABEL_MAP = {1: "REAL", 0: "FAKE"}


def detect_keywords(cleaned):
    return [k for k in SUSPICIOUS_KEYWORDS if k in cleaned]


def load_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        raise FileNotFoundError(
            "Saved model nahi mila. Pehle news_detection/train_big.py chalao."
        )
    return joblib.load(VECTORIZER_PATH), joblib.load(MODEL_PATH)


def ml_predict(vectorizer, model, text):
    vec = vectorizer.transform([text])
    label = NUMERIC_LABEL_MAP[int(model.predict(vec)[0])]
    confidence = model.predict_proba(vec).max() * 100
    if confidence < 70:
        label = "UNCERTAIN"
    return f"{label} (confidence: {confidence:.1f}%)"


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


def analyze_news(news):
    print("\n===== TRUTH SHIELD AI =====")
    cleaned_news = clean_text(news)
    print("Cleaned News:", cleaned_news)

    detected = detect_keywords(cleaned_news)

    vectorizer, model = load_model()
    prediction = ml_predict(vectorizer, model, news)

    print("\n===== ANALYSIS REPORT =====")
    if detected:
        print("Potential Suspicious Indicators Found!")
    else:
        print("No suspicious keywords detected.")

    print("Indicators:", detected)
    print("ML Prediction:", prediction)
    print("(Experimental: model English news par trained hai)")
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