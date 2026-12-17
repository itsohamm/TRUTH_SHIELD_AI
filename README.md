# TRUTH SHIELD AI 🛡️

An AI-powered fake news detector with a web app, built step by step as a learning project.

## What it does
- Cleans the news text
- Flags suspicious keywords (e.g. "shocking", "secret", "share immediately")
- Predicts **FAKE, REAL or UNCERTAIN** with a confidence score using a machine learning model
- Shows the result in a Streamlit web app
- Saves every terminal analysis to `analysis_history.json`

## How it works
1. `news_detection/prepare_data.py` merges `Fake.csv` and `True.csv` into one dataset (44,898 articles, Fake = 0, Real = 1)
2. `news_detection/train_big.py` trains TF-IDF + Logistic Regression and saves the model with joblib
3. `main.py` loads the saved model and analyses the news you enter
4. `app.py` is a Streamlit web app that uses the functions from `main.py`
5. If the model's confidence is below 70%, the result is shown as **UNCERTAIN**

## Results
- Test accuracy: **98.7%** (80/20 train-test split)

## Limitations
- Trained on English, US-politics news, so it may perform worse on other topics and languages
- The dataset is fairly "easy" (for example, real news often contains a "Reuters" tag)
- It is a learning project, so always verify news from trusted sources

## How to run
1. Install the libraries: `pip install pandas scikit-learn joblib streamlit`
2. Download the "Fake and Real News Dataset" from Kaggle and put `Fake.csv` and `True.csv` in `news_detection/`
3. Go to the `news_detection` folder and run `python prepare_data.py`, then `python train_big.py`
4. Go back to the project folder and run the terminal version: `python main.py`
5. Or run the web app: `streamlit run app.py`

## Roadmap
- [x] Text preprocessing
- [x] Train on a large dataset (44,898 articles)
- [x] "Uncertain" label for low-confidence predictions
- [x] Streamlit web app
- [ ] Hindi / Hinglish support
- [ ] AI-generated image detection

Built by Soham Wagh