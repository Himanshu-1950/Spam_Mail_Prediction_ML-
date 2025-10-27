# 📧 Spam Mail Classifier using Machine Learning

This project is a **Spam Mail Classifier** that uses machine learning models to detect whether an email message is **Spam** or **Ham (Not Spam)**.

---

## 🚀 Features
- Uses **TF-IDF Vectorization** for text preprocessing.
- Compares 5 classification algorithms:
  - Logistic Regression
  - Support Vector Machine (SVM)
  - Random Forest
  - K-Nearest Neighbors (KNN)
  - Neural Network (MLP Classifier)
- Automatically selects and saves the **best performing model**.
- Interactive **Streamlit Web App** for real-time email classification.
- Clean, modern, and responsive UI.

---

## 🧠 Tech Stack
- **Python**
- **scikit-learn**
- **Streamlit**
- **Pandas, NumPy, Matplotlib, Seaborn**
- **Joblib** (for saving models)

---

## 📂 Project Structure
```
SpamMail_Classifier/
│
├── mail_data.csv                # Dataset file
├── train_model.py               # Model training script
├── app.py                       # Streamlit web app
├── best_spam_model.pkl          # Trained best model
├── tfidf_vectorizer.pkl         # TF-IDF vectorizer
├── requirements.txt             # Project dependencies
└── README.md                    # Project documentation
```

---

## ⚙️ Installation and Setup

1. **Clone this repository**
   ```bash
   git clone https://github.com/your-username/SpamMail_Classifier.git
   cd SpamMail_Classifier
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the model (optional)**
   ```bash
   python train_model.py
   ```

4. **Run the Streamlit App**
   ```bash
   streamlit run app.py
   ```

---

## 🧾 Example Usage

Enter an email message in the input box and click **Classify**.  
- If the message is legitimate → ✅ **HAM (Not Spam)**  
- If the message is junk or unwanted → 🚫 **SPAM**

---

## 📊 Model Comparison Results (Example)

| Model               | Accuracy |
|---------------------|----------|
| Logistic Regression | 97.8%    |
| SVM                 | 98.2%    |
| Random Forest       | 96.5%    |
| KNN                 | 94.1%    |
| Neural Network      | 97.6%    |

> ✅ **Best Model:** SVM (Support Vector Machine)

---

## 🧑‍💻 Developed By
**Himanshu Khobaragade**  
ML Mini Project | 2025

---

## ⭐ Screenshot
# Visualisation
<img width="995" height="663" alt="Screenshot 2025-10-27 200206" src="https://github.com/user-attachments/assets/ebb9b247-1482-4be0-be11-246d2617c9f0" />

# Accuracy
<img width="725" height="605" alt="Screenshot 2025-10-27 200556" src="https://github.com/user-attachments/assets/bfd914aa-d70d-45b1-b69a-769331c09053" />

# Spam Mail
<img width="763" height="798" alt="Screenshot 2025-10-27 200445" src="https://github.com/user-attachments/assets/2d193f75-a0a3-4812-a319-3ca1860aeb9c" />

# Ham Mail
<img width="772" height="810" alt="Screenshot 2025-10-27 200529" src="https://github.com/user-attachments/assets/2f36d46a-9ea8-4b0a-b3b3-6c7544aa52a3" />


