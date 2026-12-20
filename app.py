import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

@st.cache_resource
def load_model():
    df = pd.read_csv("spam.csv", encoding="latin-1")[["v1", "v2"]]
    df.columns = ["label", "text"]
    df["label"] = df["label"].map({"ham": 0, "spam": 1})
    vec = TfidfVectorizer(stop_words="english")
    model = MultinomialNB()
    model.fit(vec.fit_transform(df["text"]), df["label"])
    return vec, model

vec, model = load_model()

st.title("Spam Message Detector")
msg = st.text_area("Message likho")

if st.button("Check karo"):
    pred = model.predict(vec.transform([msg]))[0]
    if pred == 1:
        st.error("Ye SPAM hai")
    else:
        st.success("Ye spam nahi hai")
