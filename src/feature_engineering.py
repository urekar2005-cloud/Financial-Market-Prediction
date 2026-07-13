import pandas as pd
import ta

df = pd.read_csv("data/jpm_merged_dataset.csv")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# ---- Technical Indicators ----
df["SMA_10"] = ta.trend.sma_indicator(df["Close"], window=10)
df["EMA_10"] = ta.trend.ema_indicator(df["Close"], window=10)
df["RSI_14"] = ta.momentum.rsi(df["Close"], window=14)

macd = ta.trend.MACD(df["Close"])
df["MACD"] = macd.macd()
df["MACD_Signal"] = macd.macd_signal()

bollinger = ta.volatility.BollingerBands(df["Close"])
df["BB_High"] = bollinger.bollinger_hband()
df["BB_Low"] = bollinger.bollinger_lband()
df["BB_Width"] = df["BB_High"] - df["BB_Low"]

# ---- Temporal Features ----
df["Day_of_Week"] = df["Date"].dt.dayofweek  # 0=Monday, 4=Friday
df["Prev_Day_Return"] = df["Daily_Return"].shift(1)
df["Rolling_Volatility_10"] = df["Daily_Return"].rolling(window=10).std()

# ---- Target Variable ----
# 1 if next day's return is positive, 0 if negative
df["Target"] = (df["Next_Day_Return"] > 0).astype(int)

print("Shape before dropping NaN rows:", df.shape)

# Technical indicators need a warm-up period (e.g. SMA_10 needs 10 days of history)
# Drop rows where these features are NaN
df_clean = df.dropna(subset=["SMA_10", "EMA_10", "RSI_14", "MACD", "MACD_Signal", "BB_Width",
                              "Prev_Day_Return", "Rolling_Volatility_10", "Next_Day_Return"])

print("Shape after dropping NaN rows:", df_clean.shape)
print("\nColumns in final dataset:")
print(df_clean.columns.tolist())

print("\nTarget variable distribution:")
print(df_clean["Target"].value_counts())

print("\nFirst 5 rows:")
print(df_clean.head())

save_path = "data/jpm_final_features.csv"
df_clean.to_csv(save_path, index=False)
print(f"\nSaved final feature dataset to {save_path}")