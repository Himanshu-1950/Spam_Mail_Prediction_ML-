import streamlit as st
import joblib

# Load Model and Vectorizer
model = joblib.load("best_spam_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Streamlit Page Setup
st.set_page_config(page_title=" Spam Mail Classifier", layout="centered")
st.title(" Spam Mail Classifier using Machine Learning")

st.markdown("""
This web app predicts whether an email message is **Spam** or **Ham (Not Spam)**  
based on a trained Machine Learning model. 
""")

st.divider()

# Text Input
user_input = st.text_area(" Enter your email message below:", height=200)

if st.button(" Classify"):
    if user_input.strip() == "":
        st.warning("Please enter some text first!")
    else:
        # Vectorize and Predict
        input_data = vectorizer.transform([user_input])
        prediction = model.predict(input_data)[0]

        if prediction == 1:
            st.success(" This message is classified as **HAM (Not Spam)**.")
            st.balloons()
        else:
            st.error(" This message is classified as **SPAM**.")
            st.snow()

st.divider()
st.caption("👨‍💻 Developed by: **Himanshu Khobaragade** | ML Mini Project")
