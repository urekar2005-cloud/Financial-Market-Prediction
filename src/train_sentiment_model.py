import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

# Load the labeled sentiment dataset
df = pd.read_csv("data/financial_news_sentiment.csv", header=None, encoding="latin-1", names=["Sentiment", "Headline"])

print("Dataset shape:", df.shape)
print(df["Sentiment"].value_counts())

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(
    df["Headline"], df["Sentiment"], test_size=0.2, random_state=42, stratify=df["Sentiment"]
)

# Convert text into numerical features using TF-IDF
vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train a Logistic Regression classifier
model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train_vec, y_train)

# Evaluate
y_pred = model.predict(X_test_vec)
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save the trained model and vectorizer for later use
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/sentiment_model.pkl")
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

print("\nModel and vectorizer saved to models/ folder")