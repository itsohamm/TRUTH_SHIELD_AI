import json
from datetime import datetime
from preprocess import clean_text


def analyze_news(news):

    if not news.strip():
        print("Please enter a news article.")
        return

    cleaned_news = clean_text(news)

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

    print("\n===== TRUTH SHIELD AI =====")
    print("Cleaned News:", cleaned_news)

    print("\n===== ANALYSIS REPORT =====")

    if detected:
        print("Potential Suspicious Indicators Found!")
        print("Indicators:", detected)
    else:
        print("No suspicious keywords detected.")

    print("Verification still required.")

    report = {
        "original_news": news,
        "cleaned_news": cleaned_news,
        "detected_keywords": detected,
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