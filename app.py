import streamlit as st, pickle

vec, model = pickle.load(open("model.pkl", "rb"))

st.title("Spam Message Detector")
msg = st.text_area("Message likho")

if st.button("Check karo"):
    pred = model.predict(vec.transform([msg]))[0]
    if pred == 1:
        st.error("Ye SPAM hai")
    else:
        st.success("Ye spam nahi hai")