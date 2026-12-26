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

        # ---------- Image check ----------
from pathlib import Path
import numpy as np
import tensorflow as tf


@st.cache_resource
def get_image_model():
    path = Path(__file__).parent / "image_detection" / "mobilenet_model.keras"
    return tf.keras.models.load_model(path)


st.header("Image Check")
photo = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"])

if photo:
    try:
        img = tf.keras.utils.load_img(photo, target_size=(224, 224))
    except Exception:
        st.warning("This file could not be read. Try another JPG or PNG.")
        st.stop()

    st.image(photo, width=300)
    batch = np.expand_dims(tf.keras.utils.img_to_array(img), axis=0)
    score = get_image_model().predict(batch, verbose=0)[0][0]

    if score >= 0.5:
        st.success(f"Looks REAL ({score * 100:.2f}%)")
    else:
        st.error(f"Looks AI-GENERATED ({(1 - score) * 100:.2f}%)")
    st.caption("This model can be wrong, especially on real camera photos.")
    