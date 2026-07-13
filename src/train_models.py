import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import joblib
import os

df = pd.read_csv("data/jpm_final_features.csv")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# Define feature columns (exclude Date, raw price columns, and target-related leakage columns)
exclude_cols = ["Date", "Target", "Next_Day_Return", "Daily_Return",
                 "Adj Close", "Close", "High", "Low", "Open"]
feature_cols = [c for c in df.columns if c not in exclude_cols]

X = df[feature_cols]
y = df["Target"]

print("Features used:", feature_cols)
print("\nTotal rows:", len(df))

# Time-based split (NOT random - respects chronological order to avoid leakage)
split_idx = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")
print(f"Train date range: {df['Date'].iloc[0]} to {df['Date'].iloc[split_idx-1]}")
print(f"Test date range: {df['Date'].iloc[split_idx]} to {df['Date'].iloc[-1]}")

# Scale features (helps Logistic Regression especially)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=200, use_label_encoder=False, eval_metric="logloss", random_state=42),
    "LightGBM": LGBMClassifier(n_estimators=200, random_state=42, verbose=-1),
}

results = []
trained_models = {}

for name, model in models.items():
    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1_Score": f1_score(y_test, y_pred),
        "ROC_AUC": roc_auc_score(y_test, y_prob),
    })
    trained_models[name] = model

results_df = pd.DataFrame(results)
print("\n=== Model Comparison ===")
print(results_df.to_string(index=False))

# Save everything needed for later phases
os.makedirs("models", exist_ok=True)
joblib.dump(trained_models["XGBoost"], "models/best_xgboost_model.pkl")
joblib.dump(trained_models["Random Forest"], "models/random_forest_model.pkl")
joblib.dump(trained_models["LightGBM"], "models/lightgbm_model.pkl")
joblib.dump(trained_models["Logistic Regression"], "models/logistic_regression_model.pkl")
joblib.dump(scaler, "models/feature_scaler.pkl")

# Save train/test splits for SHAP analysis later
X_train.to_csv("data/X_train.csv", index=False)
X_test.to_csv("data/X_test.csv", index=False)
y_train.to_csv("data/y_train.csv", index=False)
y_test.to_csv("data/y_test.csv", index=False)

results_df.to_csv("data/model_comparison_results.csv", index=False)
print("\nAll models and results saved.")