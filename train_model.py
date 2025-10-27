# 📧 Spam Detection using Multiple ML Classifiers

# === Importing Libraries ===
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
from termcolor import colored  # for colored console output

# 📂 Step 1: Load and Preprocess Dataset

print(colored("\n🔹 Loading dataset...", "cyan"))
mail_data = pd.read_csv("mail_data.csv")

# Handle missing values
mail_data = mail_data.where((pd.notnull(mail_data)), "")

# Encode labels (spam=0, ham=1)
mail_data.loc[mail_data['Category'] == 'spam', 'Category'] = 0
mail_data.loc[mail_data['Category'] == 'ham', 'Category'] = 1

X = mail_data['Message']
Y = mail_data['Category'].astype(int)

print(colored(f"✅ Dataset loaded successfully! Total samples: {len(mail_data)}", "green"))

# ✂️ Step 2: Split Data

print(colored("\n🔹 Splitting dataset into train and test sets...", "cyan"))
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)
print(colored("✅ Data split complete!", "green"))


# 🔠 Step 3: Feature Extraction (TF-IDF)

print(colored("\n🔹 Performing TF-IDF vectorization...", "cyan"))
vectorizer = TfidfVectorizer(min_df=1, stop_words='english', lowercase=True)
X_train_features = vectorizer.fit_transform(X_train)
X_test_features = vectorizer.transform(X_test)
print(colored("✅ TF-IDF transformation complete!", "green"))

# 🤖 Step 4: Train Multiple Models

print(colored("\n🔹 Training multiple models...", "cyan"))
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM": SVC(kernel='linear', probability=True),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Neural Network": MLPClassifier(hidden_layer_sizes=(100,), activation='relu', solver='adam', max_iter=300)
}

results = {}
for name, model in models.items():
    print(colored(f"➡ Training {name}...", "yellow"))
    model.fit(X_train_features, Y_train)
    Y_pred = model.predict(X_test_features)
    acc = accuracy_score(Y_test, Y_pred)
    results[name] = acc
    print(colored(f"   ✅ {name} Accuracy: {acc:.4f}", "green"))

# 🏆 Step 5: Identify the Best Model

best_model_name = max(results, key=results.get)
best_model = models[best_model_name]

print(colored("\n=========================================", "cyan"))
print(colored(f"🏆 Best Model: {best_model_name}", "magenta"))
print(colored(f"✅ Accuracy: {results[best_model_name]:.4f}", "green"))
print(colored("=========================================", "cyan"))

# 💾 Step 6: Save Model and Vectorizer

joblib.dump(best_model, "best_spam_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
print(colored("\n💾 Model and Vectorizer saved successfully!", "green"))

# 📊 Step 7: Visualize Model Comparison

plt.figure(figsize=(8,5))
sns.barplot(x=list(results.keys()), y=list(results.values()), palette="viridis")
plt.title("📈 Model Accuracy Comparison", fontsize=14)
plt.ylabel("Accuracy")
plt.xticks(rotation=20)
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()
