import re

def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    text = re.sub(r'\s+', ' ', text).strip()

    return text


if __name__ == "__main__":

    news = input("Enter News Article: ")

    cleaned_news = clean_text(news)

    print("\nCleaned News:")
    print(cleaned_news)