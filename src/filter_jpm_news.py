import pandas as pd

file_path = "data/msft_dated_news_raw.csv"

print("Loading full dataset...")
df = pd.read_csv(file_path)

df["stock_clean"] = df["stock"].astype(str).str.strip().str.upper()
jpm_df = df[df["stock_clean"] == "JPM"].copy()

print("\nJPM rows found:", len(jpm_df))

jpm_df["date"] = pd.to_datetime(jpm_df["date"], errors="coerce")

print("\nDate range for JPM headlines:")
print("Earliest:", jpm_df["date"].min())
print("Latest:", jpm_df["date"].max())

print("\nRows per year:")
print(jpm_df["date"].dt.year.value_counts().sort_index())

save_path = "data/jpm_news_filtered.csv"
jpm_df.drop(columns=["stock_clean"]).to_csv(save_path, index=False)
print(f"\nSaved filtered JPM news to {save_path}")