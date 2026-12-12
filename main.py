def analyze_news(news):

    news = news.lower().strip()

    if not news:
        print("Error: Please enter a news article.")
        return

    suspicious_words = [
        "shocking",
        "unbelievable",
        "secret cure",
        "share immediately",
        "100% guaranteed"
    ]

    detected = []

    for word in suspicious_words:
        if word in news:
            detected.append(word)

    print("\n===== ANALYSIS REPORT =====")

    if detected:
        print("Potential Suspicious Indicators Found!")
        print("Indicators:", detected)

    else:
        print("No suspicious keywords detected.")

    print("Verification still required.")
    print("===========================")


print("WELCOME TO TRUTH SHIELD AI")

article = input("\nEnter News Article: ")

analyze_news(article)
