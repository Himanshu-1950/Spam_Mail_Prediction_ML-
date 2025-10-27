import streamlit as st
import joblib

# =========================================================
# 🚀 Load Trained Model and TF-IDF Vectorizer
# =========================================================
model = joblib.load("best_spam_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# =========================================================
# 🎨 Streamlit Page Setup
# =========================================================
st.set_page_config(
    page_title="📧 Spam Mail Classifier",
    page_icon="📩",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom CSS for better look
st.markdown("""
    <style>
        body {
            background-color: #f7f9fc;
        }
        .stTextArea textarea {
            border: 2px solid #4b9cd3;
            border-radius: 10px;
            font-size: 16px;
        }
        .stButton>button {
            background-color: #4b9cd3;
            color: white;
            border-radius: 10px;
            font-size: 18px;
            height: 3em;
            width: 100%;
        }
        .stButton>button:hover {
            background-color: #337ab7;
        }
    </style>
""", unsafe_allow_html=True)

# =========================================================
# 🏷️ App Header
# =========================================================
st.title("📧 Spam Mail Classifier")
st.subheader("🔍 Predict whether an email is **Spam** or **Ham (Not Spam)**")

st.markdown("""
This web app uses a **Machine Learning model** trained on email datasets  
to identify if a message is spam or safe.  
""")

st.divider()

# =========================================================
# ✉️ User Input
# =========================================================
user_input = st.text_area("✏️ Enter your email message below:", height=200, placeholder="Type your email content here...")

# =========================================================
# 🧠 Classification
# =========================================================
if st.button("🚀 Classify Message"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text to classify.")
    else:
        # Vectorize and Predict
        input_data = vectorizer.transform([user_input])
        prediction = model.predict(input_data)[0]
        prob = getattr(model, "predict_proba", lambda x: [[None, None]])(input_data)

        if prediction == 1:
            st.success("✅ This message is classified as **HAM (Not Spam)**.")
            st.balloons()
            if prob[0][1] is not None:
                st.write(f"**Confidence:** {prob[0][1]*100:.2f}%")
        else:
            st.error("🚫 This message is classified as **SPAM**.")
            st.snow()
            if prob[0][0] is not None:
                st.write(f"**Confidence:** {prob[0][0]*100:.2f}%")

st.divider()

# =========================================================
# 👨‍💻 Footer
# =========================================================
st.caption("📘 Developed by: **Himanshu Khobaragade** | Machine Learning Mini Project")
st.caption("💡 Built with Streamlit, Scikit-learn & TF-IDF")
