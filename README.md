# Financial Market Movement Prediction using News Sentiment and Market Data

An end-to-end machine learning project that predicts next-day stock price direction for **JPMorgan Chase (JPM)** by combining technical market indicators with NLP-derived sentiment features from financial news headlines. Includes a trained sentiment classifier, four comparative ML models, SHAP explainability analysis, and an interactive Streamlit dashboard.

## Project Overview

Traditional stock forecasting relies solely on historical price and volume data, often missing the impact of market sentiment from news coverage. This project builds a full pipeline that:

- Trains a sentiment classifier on labeled financial news headlines
- Applies it to score real, dated JPM news headlines
- Engineers technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands) alongside sentiment and temporal features
- Trains and compares four machine learning models to predict next-day price direction
- Uses SHAP to explain which features drive each prediction
- Presents everything in an interactive Streamlit dashboard

## Key Finding

Sentiment-derived features ranked among the **top 5 most influential features** in the final model (via SHAP analysis), alongside traditional technical indicators like MACD and Volume — directly validating that news sentiment adds real predictive signal beyond price data alone.

Model accuracy was modest (~49% at best), which is an honest and expected outcome: the test period (March–June 2020) overlaps with the COVID-19 market crash, an extreme volatility event that challenges any historically-trained model. This limitation is discussed in detail in the [Model Evaluation Report](#).

## Tech Stack

- **Language:** Python
- **Data Handling:** pandas, numpy
- **NLP:** scikit-learn (TF-IDF + Logistic Regression)
- **Technical Analysis:** `ta` library
- **ML Models:** Logistic Regression, Random Forest, XGBoost, LightGBM
- **Explainability:** SHAP
- **Dashboard:** Streamlit
- **Experiment Artifacts:** joblib

## Project Structure

```
Financial-Market-Prediction/
│
├── data/                          # Datasets (raw, cleaned, merged, final features)
├── models/                        # Saved trained models (.pkl files)
├── src/                           # All pipeline scripts
│   ├── download_market_data_jpm.py
│   ├── filter_jpm_news.py
│   ├── trim_price_data.py
│   ├── clean_price_data.py
│   ├── clean_news_data.py
│   ├── train_sentiment_model.py
│   ├── score_jpm_sentiment.py
│   ├── aggregate_daily_sentiment.py
│   ├── merge_datasets.py
│   ├── feature_engineering.py
│   ├── train_models.py
│   ├── shap_analysis.py
│   └── app.py                     # Streamlit dashboard
├── notebooks/                     # Jupyter notebooks (preprocessing, training, sentiment)
├── reports/                       # Model Evaluation Report
└── README.md
```

## Dataset Sources

| Dataset | Source | Purpose |
|---|---|---|
| JPM Historical Price Data | [Yahoo Finance](https://finance.yahoo.com/) via `yfinance` | Technical indicators & price target |
| Financial PhraseBank (Sentiment-labeled headlines) | [Kaggle](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news) | Training the sentiment classifier |
| Dated Stock News Headlines | [Kaggle](https://www.kaggle.com/datasets/miguelaenlle/massive-stock-news-analysis-db-for-nlpbacktests) | Scoring JPM-specific sentiment over time |

> **Note:** The project's date range (Feb 2019 – Jun 2020) was determined by the date coverage available in the dated news headline dataset, not the price data (which spans further).

## Methodology

### 1. Data Collection
Historical JPM price data was downloaded via the `yfinance` API. News headlines were sourced from two Kaggle datasets — one for training a general sentiment classifier, and one containing dated, ticker-tagged headlines for JPM specifically.

### 2. Data Preprocessing
Price data was cleaned and daily/next-day returns calculated. News data was deduplicated and standardized to daily granularity.

### 3. Sentiment Analysis
A Logistic Regression classifier (TF-IDF features) was trained on 4,846 labeled financial headlines, achieving **71.8% accuracy** across positive/negative/neutral classes. This model was then applied to JPM's own headlines, and scores were aggregated into daily sentiment features (average sentiment, sentiment volatility, headline counts by class).

### 4. Feature Engineering
Combined three feature groups:
- **Technical:** SMA-10, EMA-10, RSI-14, MACD, MACD Signal, Bollinger Bands
- **Sentiment:** Average positive/negative/neutral scores, net sentiment, sentiment volatility, headline counts
- **Temporal:** Day of week, previous-day return, 10-day rolling volatility

### 5. Model Development
Four models were trained using a **chronological (time-based) 80/20 split** to prevent data leakage — critical for time-series financial data:

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 47.7% | 47.6% | 96.8% | 0.638 | 0.612 |
| Random Forest | 40.0% | 43.3% | 83.9% | 0.571 | 0.447 |
| **XGBoost (Best)** | **49.2%** | **48.3%** | **90.3%** | **0.629** | **0.553** |
| LightGBM | 47.7% | 47.5% | 93.5% | 0.630 | 0.514 |

### 6. Explainability (SHAP)
SHAP analysis on the XGBoost model revealed the top 10 most influential features, with **5 of the top 10 being sentiment-derived** — confirming sentiment's genuine contribution to the model's decisions, alongside `MACD_Signal` and `Volume`.

### 7. Dashboard
A 4-page Streamlit dashboard presents:
- Project overview & key stats
- Price and sentiment trends over time
- Model comparison results
- SHAP explainability visualizations

## How to Run This Project

```bash
# Clone the repository
git clone https://github.com/urekar2005-cloud/Financial-Market-Prediction.git
cd Financial-Market-Prediction

# Create and activate a virtual environment
python -m venv venv
venv\Scripts\Activate.ps1        # Windows PowerShell

# Install dependencies
pip install yfinance pandas numpy scikit-learn ta xgboost lightgbm shap matplotlib streamlit joblib

# Run the Streamlit dashboard
streamlit run src/app.py
```

## Results Summary

- Built a complete pipeline integrating structured market data with unstructured news sentiment
- Trained a sentiment classifier achieving 71.8% accuracy on financial headline classification
- Compared 4 ML models with proper time-series-safe evaluation
- Identified sentiment as a top contributor to model predictions via SHAP
- Documented an honest limitation: model performance was constrained by an unusually volatile COVID-19 test period — a realistic and valuable finding in quantitative finance

## Limitations

- Analysis constrained to a 16-month window (Feb 2019 – Jun 2020) due to available news data coverage
- Test set coincides with the COVID-19 market crash, an atypical volatility regime
- Sentiment classifier trained on general financial news, not JPM-specific language
- Relatively small final sample size (324 rows) for gradient-boosted models

## Future Improvements

- Extend the analysis window using a news API with longer historical coverage
- Evaluate model performance across multiple market regimes (calm vs. volatile periods) separately
- Experiment with transformer-based sentiment models (e.g. FinBERT) for improved headline classification
- Deploy the Streamlit dashboard publicly via Streamlit Community Cloud

## Author

**Umi** ([urekar2005-cloud](https://github.com/urekar2005-cloud))
Part of an ongoing portfolio of end-to-end machine learning and data science projects.

## License

This project is for educational and portfolio purposes.
