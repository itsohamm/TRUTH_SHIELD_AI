import json
from datetime import datetime
import pandas as pd

from preprocess import clean_text
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def analyze_news(news):

    if not news.strip():
        print("Please enter a news article.")
        return

    cleaned_news = clean_text(news)

    # 1. Rule-based detection
    suspicious_words = [
        "shocking",
        "unbelievable",
        "secret cure",
        "share immediately",
        "100 guaranteed"
    ]

    detected = []

    for word in suspicious_words:
        if word in cleaned_news:
            detected.append(word)

    # 2. Load dataset
    data = pd.read_csv("news_detection/dataset.csv")

    X = data["text"].apply(clean_text)
    y = data["label"]

    # 3. Train ML model
    vectorizer = TfidfVectorizer()
    X_vectorized = vectorizer.fit_transform(X)

    model = LogisticRegression()
    model.fit(X_vectorized, y)

    # 4. Predict new news
    news_vectorized = vectorizer.transform([cleaned_news])
    prediction = model.predict(news_vectorized)[0]

    # 5. Display report
    print("\n===== TRUTH SHIELD AI =====")
    print("Cleaned News:", cleaned_news)

    print("\n===== ANALYSIS REPORT =====")

    if detected:
        print("Potential Suspicious Indicators Found!")
    else:
        print("No suspicious keywords detected.")

    print("Indicators:", detected)
    print("ML Prediction:", prediction)
    print("Verification still required.")

    # 6. Save history
    report = {
        "original_news": news,
        "cleaned_news": cleaned_news,
        "detected_keywords": detected,
        "ml_prediction": prediction,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    try:
        with open("analysis_history.json", "a", encoding="utf-8") as file:
            file.write(json.dumps(report) + "\n")

        print("Analysis saved successfully!")

    except OSError:
        print("Could not save analysis history.")


print("WELCOME TO TRUTH SHIELD AI")

article = input("\nEnter News Article: ")

analyze_news(article)