import streamlit as st
import pandas as pd
import joblib
from PIL import Image

st.set_page_config(page_title="JPM Market Movement Predictor", layout="wide")

st.title("📈 JPMorgan (JPM) Market Movement Prediction")
st.markdown("Predicting next-day stock direction using technical indicators and news sentiment")

# Load data
df = pd.read_csv("data/jpm_final_features.csv")
df["Date"] = pd.to_datetime(df["Date"])

results = pd.read_csv("data/model_comparison_results.csv")
importance = pd.read_csv("data/shap_feature_importance.csv")

# ---- Sidebar ----
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["Overview", "Price & Sentiment Trends", "Model Performance", "Explainability (SHAP)"])

# ---- Page 1: Overview ----
if page == "Overview":
    st.header("Project Overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Trading Days", len(df))
    col2.metric("Date Range", f"{df['Date'].min().date()} to {df['Date'].max().date()}")
    col3.metric("Up Days / Down Days", f"{df['Target'].sum()} / {len(df) - df['Target'].sum()}")

    st.subheader("Sample Data")
    st.dataframe(df.head(10))

    st.markdown("""
    **Important Note:** Due to news dataset limitations, this project covers Feb 2019 to June 2020.
    This period notably includes the COVID-19 market crash and recovery, which represents an
    extreme, unprecedented volatility event that significantly challenges predictive modeling.
    """)

# ---- Page 2: Price & Sentiment Trends ----
elif page == "Price & Sentiment Trends":
    st.header("Price & Sentiment Trends")

    st.subheader("Closing Price Over Time")
    st.line_chart(df.set_index("Date")["Close"])

    st.subheader("Net Sentiment Over Time")
    st.line_chart(df.set_index("Date")["net_sentiment"])

    st.subheader("Daily News Volume")
    st.bar_chart(df.set_index("Date")["news_count"])

# ---- Page 3: Model Performance ----
elif page == "Model Performance":
    st.header("Model Comparison")
    st.dataframe(results.style.highlight_max(axis=0, subset=["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"]))

    st.markdown("""
    **Note on Performance:** All models perform close to the 50% baseline. This is an honest and
    expected outcome — the test period (March-June 2020) overlaps with the COVID-19 market crash,
    an extreme volatility event that breaks typical historical patterns. This demonstrates a
    realistic limitation of predictive modeling during black swan events.
    """)

    best_model_row = results.loc[results["Accuracy"].idxmax()]
    st.success(f"Best performing model: **{best_model_row['Model']}** (Accuracy: {best_model_row['Accuracy']:.2%})")

# ---- Page 4: Explainability ----
elif page == "Explainability (SHAP)":
    st.header("Model Explainability (SHAP Analysis)")

    st.subheader("Top 10 Most Influential Features")
    st.dataframe(importance.head(10))

    st.subheader("SHAP Summary Plot")
    st.image("data/shap_summary_plot.png")

    st.subheader("SHAP Feature Importance (Bar Chart)")
    st.image("data/shap_bar_plot.png")

    st.markdown("""
    **Key Insight:** Sentiment-based features (average negative/positive/neutral sentiment,
    sentiment volatility) rank among the top 10 most influential features — alongside
    technical indicators like MACD and Volume. This validates that news sentiment adds
    real predictive signal beyond pure price-based technical analysis.
    """)

st.sidebar.markdown("---")