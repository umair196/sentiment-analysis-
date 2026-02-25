import streamlit as st
from transformers import pipeline

st.title("Sentiment Analyzer - New Review")
# Load model once
@st.cache_resource
def load_model():
    return pipeline("sentiment-analysis", model="sarahai/movie-sentiment-analysis")

classifier = load_model()

# Input box
text = st.text_area("Enter your review:")

# Analyze button
if st.button("Analyze"):
    if text.strip() == "":
        st.warning("Please enter a review first.")
    else:
        # Run the classifier
        result = classifier(text, truncation=True)
        sentiment = result[0]["label"]
        confidence = result[0]["score"]
        # Show result
        st.success(f"Prediction: {sentiment} ({confidence:.2f} confidence)")
       