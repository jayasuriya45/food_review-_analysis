import streamlit as st
import pickle
import re

model = pickle.load(open("logstic.pkl", "rb"))
vectorizer = pickle.load(open("tfv.pkl", "rb"))

st.title(" Food review Analysis App")

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)   # remove symbols/numbers
    text = text.strip()
    return text

text = st.text_area("Enter your review:")

if st.button("Predict"):
    cleaned = clean_text(text)
    data = vectorizer.transform([cleaned])
    prediction = model.predict(data)

    if prediction[0] == 0:
        st.error("Negative Sentiment 😞")

    elif prediction[0] == 1:
        st.info("Neutral Sentiment 😐")

    else:
        st.success("Positive Sentiment 😊")
