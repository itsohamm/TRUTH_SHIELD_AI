# TRUTH SHIELD AI 🛡️

An AI-powered fake news detector, built step by step as a learning project.

## What it does
- Cleans the news text
- Flags suspicious keywords (e.g. "shocking", "secret", "share immediately")
- Predicts **FAKE or REAL** with a confidence score using a machine learning model
- Saves every analysis to `analysis_history.json`

## How it works
1. `news_detection/prepare_data.py` merges `Fake.csv` and `True.csv` into one dataset (44,898 articles, Fake = 0, Real = 1)
2. `news_detection/train_big.py` trains TF-IDF + Logistic Regression and saves the model with joblib
3. `main.py` loads the saved model and analyses the news you enter

## Results
- Test accuracy: **98.7%** (80/20 train-test split)

## Limitations
- Trained on English, US-politics news, so it may perform worse on other topics and languages
- The dataset is fairly "easy" (for example, real news often contains a "Reuters" tag)
- It is a learning project, so always verify news from trusted sources

## How to run
1. Install the libraries: `pip install pandas scikit-learn joblib`
2. Download the "Fake and Real News Dataset" from Kaggle and put `Fake.csv` and `True.csv` in `news_detection/`
3. Run `python news_detection/prepare_data.py` (from inside `news_detection`)
4. Run `python train_big.py` (from inside `news_detection`)
5. Run `python main.py` from the project folder

## Roadmap
- [ ] "Uncertain" label for low-confidence predictions
- [ ] Streamlit web app
- [ ] Hindi / Hinglish support
- [ ] AI-generated image detection

Built by Soham Wagh
