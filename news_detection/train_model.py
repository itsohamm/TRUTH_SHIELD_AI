import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
data = pd.read_csv("news_detection/dataset.csv")

X = data["text"]
y = data["label"]

# Convert text into numbers
vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Train model
model = LogisticRegression()
model.fit(X_vectorized, y)

print("MODEL TRAINED SUCCESSFULLY!")

# Take new news from user
news = input("\nEnter news to check: ")

# Convert new news into numbers
news_vectorized = vectorizer.transform([news])

# Predict result
prediction = model.predict(news_vectorized)

print("\n===== TRUTH SHIELD AI =====")
print("Prediction:", prediction[0])
print("Note: This is an experimental prediction, not proof of truth.")