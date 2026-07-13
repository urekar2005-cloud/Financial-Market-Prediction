import pandas as pd

df = pd.read_csv("data/JPM_market_data.csv")
df["Date"] = pd.to_datetime(df["Date"])

start_date = "2019-01-01"
end_date = "2020-06-03"

trimmed = df[(df["Date"] >= start_date) & (df["Date"] <= end_date)].copy()

print(f"Original rows: {len(df)}")
print(f"Trimmed rows: {len(trimmed)}")
print(f"\nDate range: {trimmed['Date'].min()} to {trimmed['Date'].max()}")
print(trimmed.head())

trimmed.to_csv("data/JPM_market_data_trimmed.csv", index=False)
print("\nSaved to data/JPM_market_data_trimmed.csv")