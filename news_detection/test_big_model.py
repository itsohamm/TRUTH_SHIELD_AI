import joblib

model = joblib.load("fake_news_model.joblib")
vectorizer = joblib.load("vectorizer.joblib")

news = input("Enter news: ")

vec = vectorizer.transform([news])
result = model.predict(vec)[0]
confidence = model.predict_proba(vec).max() * 100

print("Prediction:", "REAL" if result == 1 else "FAKE")
print("Confidence:", round(confidence, 1), "%")