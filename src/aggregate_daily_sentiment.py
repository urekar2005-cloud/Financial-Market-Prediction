import pandas as pd

df = pd.read_csv("data/jpm_news_scored.csv")
df["date"] = pd.to_datetime(df["date"])

# Aggregate per day
daily = df.groupby("date").agg(
    avg_positive=("positive", "mean"),
    avg_negative=("negative", "mean"),
    avg_neutral=("neutral", "mean"),
    news_count=("headline", "count"),
    positive_count=("sentiment", lambda x: (x == "positive").sum()),
    negative_count=("sentiment", lambda x: (x == "negative").sum()),
    neutral_count=("sentiment", lambda x: (x == "neutral").sum()),
).reset_index()

# Net sentiment score: positive minus negative (ranges roughly -1 to 1)
daily["net_sentiment"] = daily["avg_positive"] - daily["avg_negative"]

# Sentiment volatility: how much sentiment swung that day (std dev of positive scores)
daily_std = df.groupby("date")["positive"].std().reset_index()
daily_std.columns = ["date", "sentiment_volatility"]
daily = daily.merge(daily_std, on="date", how="left")
daily["sentiment_volatility"] = daily["sentiment_volatility"].fillna(0)

print("Total days with news:", len(daily))
print("\nFirst 5 rows:")
print(daily.head())

print("\nSummary stats:")
print(daily.describe())

save_path = "data/jpm_daily_sentiment.csv"
daily.to_csv(save_path, index=False)
print(f"\nSaved daily aggregated sentiment to {save_path}")