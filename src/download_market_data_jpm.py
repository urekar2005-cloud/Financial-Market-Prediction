import yfinance as yf
import pandas as pd
import os

os.makedirs("data", exist_ok=True)

ticker = "JPM"
print(f"Downloading historical data for {ticker}...")

df = yf.download(ticker, start="2019-01-01", end="2025-12-31", auto_adjust=False)

if isinstance(df.columns, pd.MultiIndex):
    df.columns = [col[0] for col in df.columns]

df.reset_index(inplace=True)

save_path = os.path.join("data", "JPM_market_data.csv")
df.to_csv(save_path, index=False)

print(f"Saved {len(df)} rows to {save_path}")
print(df.head())