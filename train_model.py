import pandas as pd
import numpy as np
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# Load dataset
mail_data = pd.read_csv("mail_data.csv")

mail_data = mail_data.where((pd.notnull(mail_data)), "")
mail_data.loc[mail_data['Category'] == 'spam', 'Category'] = 0
mail_data.loc[mail_data['Category'] == 'ham', 'Category'] = 1

X = mail_data['Message']
Y = mail_data['Category'].astype(int)


X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(min_df=1, stop_words='english', lowercase=True)
X_train_features = vectorizer.fit_transform(X_train)
X_test_features = vectorizer.transform(X_test)

# Train Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM": SVC(kernel='linear'),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Neural Network": MLPClassifier(hidden_layer_sizes=(100,), activation='relu', solver='adam', max_iter=300)
}

results = {}
for name, model in models.items():
    model.fit(X_train_features, Y_train)
    Y_pred = model.predict(X_test_features)
    acc = accuracy_score(Y_test, Y_pred)
    results[name] = acc
    print(f"{name} Accuracy: {acc:.4f}")

# Find Best Model
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]
print(f"\n Best Model: {best_model_name} | Accuracy: {results[best_model_name]:.4f}")

# Save Model and Vectorizer
joblib.dump(best_model, "best_spam_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
print(" Model and Vectorizer Saved Successfully!")
