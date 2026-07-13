import pandas as pd

df = pd.read_csv("data/JPM_market_data_trimmed.csv")
df["Date"] = pd.to_datetime(df["Date"])

print("Checking for missing values:")
print(df.isnull().sum())

# Sort by date just in case
df = df.sort_values("Date").reset_index(drop=True)

# Calculate daily return (% change in closing price)
df["Daily_Return"] = df["Close"].pct_change()

# Calculate next-day return (this will help build our target variable later)
df["Next_Day_Return"] = df["Daily_Return"].shift(-1)

print("\nFirst 5 rows after adding returns:")
print(df.head())

print("\nLast 5 rows (last row will have NaN for Next_Day_Return - that's expected):")
print(df.tail())

save_path = "data/JPM_price_cleaned.csv"
df.to_csv(save_path, index=False)
print(f"\nSaved cleaned price data to {save_path}")