import pandas as pd
import joblib

# Load trained model and vectorizer
model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# Load cleaned JPM news
df = pd.read_csv("data/jpm_news_cleaned.csv")

print("Total JPM headlines:", len(df))

# Vectorize and predict
X_vec = vectorizer.transform(df["headline"])
df["sentiment"] = model.predict(X_vec)

# Also get prediction probabilities (confidence scores)
probs = model.predict_proba(X_vec)
prob_df = pd.DataFrame(probs, columns=model.classes_)
df = pd.concat([df.reset_index(drop=True), prob_df.reset_index(drop=True)], axis=1)

print("\nSentiment distribution on JPM headlines:")
print(df["sentiment"].value_counts())

print("\nFirst 5 rows:")
print(df.head())

save_path = "data/jpm_news_scored.csv"
df.to_csv(save_path, index=False)
print(f"\nSaved scored JPM news to {save_path}")