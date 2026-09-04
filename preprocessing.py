import pandas as pd
import numpy as np
import re
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix

# Load datasets
fake = pd.read_csv(r"C:\Users\BIT\OneDrive\Desktop\fake news detection and source culstring\archive (6)\Fake.csv")
true = pd.read_csv(r"C:\Users\BIT\OneDrive\Desktop\fake news detection and source culstring\archive (6)\True.csv")

# Add labels
fake["label"] = 0
true["label"] = 1

# Combine datasets
data = pd.concat([fake, true], axis=0)

# Keep only required columns
data = data[["text", "label"]]

# Shuffle dataset
data = data.sample(frac=1, random_state=42)

# -------------------------------
# Text Cleaning Function
# -------------------------------

def clean_text(text):

    text = text.lower()

    text = re.sub(r"http\S+", "", text)

    text = re.sub(r"[^a-zA-Z ]", "", text)

    text = re.sub(r"\s+", " ", text)

    return text


data["text"] = data["text"].apply(clean_text)

# -------------------------------
# Dataset Visualization
# -------------------------------

sns.countplot(x=data["label"])

plt.title("Distribution of Fake vs Real News")

plt.show()

# -------------------------------
# Feature Extraction
# -------------------------------

vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(data["text"])

y = data["label"]

# -------------------------------
# Train Test Split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# Logistic Regression Model
# -------------------------------

log_model = LogisticRegression()

log_model.fit(X_train, y_train)

y_pred = log_model.predict(X_test)

print("\nLogistic Regression Accuracy:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -------------------------------
# Confusion Matrix Visualization
# -------------------------------

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

plt.title("Confusion Matrix")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.show()

# -------------------------------
# Linear Regression (for comparison)
# -------------------------------

lin_model = LinearRegression()

lin_model.fit(X_train.toarray(), y_train)

y_pred_lin = lin_model.predict(X_test.toarray())

# Convert predictions to class labels
y_pred_lin = [1 if i > 0.5 else 0 for i in y_pred_lin]

print("\nLinear Regression Accuracy:")
print(accuracy_score(y_test, y_pred_lin))

# -------------------------------
# Plot Model Accuracy Comparison
# -------------------------------

models = ["Logistic Regression", "Linear Regression"]

scores = [
    accuracy_score(y_test, y_pred),
    accuracy_score(y_test, y_pred_lin)
]

sns.barplot(x=models, y=scores)

plt.title("Model Accuracy Comparison")

plt.ylabel("Accuracy")

plt.show()