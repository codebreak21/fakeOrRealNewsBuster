import streamlit as st
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# -----------------------------
# Load saved model and vectorizer
# -----------------------------
model = joblib.load("model.joblib")
tfidf = joblib.load("tfidf_vectorizer.joblib")

# -----------------------------
# Text Cleaning Function
# -----------------------------
nltk.download('stopwords', quiet=True)
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

# -----------------------------
# Streamlit App UI
# -----------------------------
st.set_page_config(page_title="Fake News Buster 📰", page_icon="🕵️", layout="centered")

st.title("📰 Fake News Buster")
st.markdown("Check if a news article is **FAKE or REAL** using AI model 🤖")

# Input box
news_text = st.text_area("Enter the news text below:", height=200)

if st.button("Check News"):
    if news_text.strip() == "":
        st.warning("⚠️ Please enter some text first!")
    else:
        cleaned_text = clean_text(news_text)
        vectorized = tfidf.transform([cleaned_text])
        prediction = model.predict(vectorized)[0]
        
        if prediction == "FAKE":
            st.error("❌ This looks like **FAKE NEWS!**")
        else:
            st.success("✅ This is **REAL NEWS!**")

st.markdown("---")
st.caption("Made with ❤️ by Ashutosh using Streamlit")
