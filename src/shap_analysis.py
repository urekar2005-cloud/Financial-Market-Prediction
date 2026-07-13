import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Load model and test data
model = joblib.load("models/best_xgboost_model.pkl")
X_test = pd.read_csv("data/X_test.csv")

print("Generating SHAP values...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# Summary plot: overall feature importance
plt.figure()
shap.summary_plot(shap_values, X_test, show=False)
plt.tight_layout()
plt.savefig("data/shap_summary_plot.png", dpi=150)
plt.close()
print("Saved SHAP summary plot to data/shap_summary_plot.png")

# Bar plot: mean absolute SHAP value per feature
plt.figure()
shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig("data/shap_bar_plot.png", dpi=150)
plt.close()
print("Saved SHAP bar plot to data/shap_bar_plot.png")

# Print top 10 most important features numerically
importance = pd.DataFrame({
    "feature": X_test.columns,
    "mean_abs_shap": abs(shap_values).mean(axis=0)
}).sort_values("mean_abs_shap", ascending=False)

print("\nTop 10 most influential features:")
print(importance.head(10).to_string(index=False))

importance.to_csv("data/shap_feature_importance.csv", index=False)
print("\nSaved feature importance table to data/shap_feature_importance.csv")