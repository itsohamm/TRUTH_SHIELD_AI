import streamlit as st
from main import clean_text, detect_keywords, load_model, ml_predict

st.set_page_config(page_title="TRUTH SHIELD AI", page_icon="🛡️")

st.title("🛡️ TRUTH SHIELD AI")
st.write("Paste a news article below and check whether it looks FAKE, REAL or UNCERTAIN.")


@st.cache_resource
def get_model():
    return load_model()


vectorizer, model = get_model()

news = st.text_area("Enter news article", height=200)

if st.button("Analyze"):
    if not news.strip():
        st.warning("Please enter some text first.")
    else:
        cleaned = clean_text(news)
        keywords = detect_keywords(cleaned)
        prediction = ml_predict(vectorizer, model, news)

        st.subheader("Result")
        if prediction.startswith("FAKE"):
            st.error(prediction)
        elif prediction.startswith("REAL"):
            st.success(prediction)
        else:
            st.warning(prediction)

        if keywords:
            st.warning("Suspicious keywords found: " + ", ".join(keywords))
        else:
            st.info("No suspicious keywords detected.")

        st.caption("Experimental: the model is trained on English news. Always verify from trusted sources.")