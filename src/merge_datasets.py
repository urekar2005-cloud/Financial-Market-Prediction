import pandas as pd

# Load both cleaned datasets
price = pd.read_csv("data/JPM_price_cleaned.csv")
sentiment = pd.read_csv("data/jpm_daily_sentiment.csv")

price["Date"] = pd.to_datetime(price["Date"])
sentiment["date"] = pd.to_datetime(sentiment["date"])

# Merge: keep all trading days, attach sentiment where available
merged = price.merge(sentiment, left_on="Date", right_on="date", how="left")
merged = merged.drop(columns=["date"])

print("Total trading days:", len(merged))
print("Trading days WITH news sentiment:", merged["news_count"].notna().sum())
print("Trading days WITHOUT news sentiment:", merged["news_count"].isna().sum())

# For days with no news, fill sentiment features with neutral defaults
sentiment_cols = ["avg_positive", "avg_negative", "avg_neutral", "news_count",
                   "positive_count", "negative_count", "neutral_count",
                   "net_sentiment", "sentiment_volatility"]

for col in sentiment_cols:
    if col in ["news_count", "positive_count", "negative_count", "neutral_count"]:
        merged[col] = merged[col].fillna(0)
    else:
        merged[col] = merged[col].fillna(0)  # neutral sentiment default = 0 net sentiment

print("\nMissing values after filling:")
print(merged.isnull().sum())

print("\nFirst 5 rows:")
print(merged.head())

save_path = "data/jpm_merged_dataset.csv"
merged.to_csv(save_path, index=False)
print(f"\nSaved merged dataset to {save_path}")