import pandas as pd

df = pd.read_csv("data/jpm_news_filtered.csv")

print("Original rows:", len(df))
print("\nMissing values:")
print(df.isnull().sum())

# Remove duplicate headlines
df = df.drop_duplicates(subset=["headline"])
print("\nRows after removing duplicate headlines:", len(df))

# Convert date to datetime and keep only the date part (drop time)
df["date"] = pd.to_datetime(df["date"]).dt.date

# Keep only the columns we actually need
df = df[["date", "headline"]]

print("\nFirst 5 rows:")
print(df.head())

save_path = "data/jpm_news_cleaned.csv"
df.to_csv(save_path, index=False)
print(f"\nSaved cleaned news data to {save_path}")